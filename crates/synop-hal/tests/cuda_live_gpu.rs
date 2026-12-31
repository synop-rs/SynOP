//! Live CUDA Driver API + NVRTC integration tests on real GPU hardware (< 2 MiB buffer VRAM).
//!
//! Verifies:
//! 1. Runtime `libcuda.so.1` (`cuGetProcAddress_v2`) + `libnvrtc.so.12` dynamic loading (0 static link).
//! 2. Real GPU `vec_add_f32` kernel + CUDA timing events (`elapsed_ms`).
//! 3. Real GPU `MXFP4 (E2M1 + E8M0)` dequantization kernel with **0-ULP bit-exact parity** vs `synop-dtype`.
//! 4. Real GPU `GGUF Q4_0` (`18B align(1)` wire format) dequantization kernel with **0-ULP bit-exact parity** vs `synop-dtype`.

use std::sync::Arc;
use synop_dtype::*;
use synop_hal::*;

#[test]
fn test_nvrtc_sm121_target_selection() {
    // Exercise the toolkit boundary on CPU-only CI, without loading the CUDA driver.
    let fallback = NvrtcTargetResolver::resolve_for_nvrtc(121, 12, 8);
    assert_eq!(fallback.requested_sm, 121);
    assert_eq!(fallback.resolved_sm, 120);
    assert_eq!(fallback.arch_flag, "--gpu-architecture=compute_120");
    assert!(fallback.clamped_by_toolkit);
    assert_eq!(fallback.effective_fa, FlashAttentionVersion::Fa2WarpMma);

    let sm120 = NvrtcTargetResolver::resolve_for_nvrtc(120, 12, 8);
    assert_eq!(sm120.arch_flag, "--gpu-architecture=compute_120a");
    assert!(!sm120.clamped_by_toolkit);
    let sm121 = NvrtcTargetResolver::resolve_for_nvrtc(121, 12, 9);
    assert_eq!(sm121.arch_flag, "--gpu-architecture=compute_121a");
    assert!(!sm121.clamped_by_toolkit);
}

#[test]
fn test_nvrtc_forward_compat_never_emits_arch_suffix_on_fallback() {
    // SM103 (Blackwell Ultra) on NVRTC 12.8 must use generic `compute_100`, never `compute_100a`.
    let sm103_cu128 = NvrtcTargetResolver::resolve_for_nvrtc(103, 12, 8);
    assert_eq!(sm103_cu128.resolved_sm, 100);
    assert_eq!(sm103_cu128.arch_flag, "--gpu-architecture=compute_100");
    assert!(sm103_cu128.clamped_by_toolkit);
    assert_eq!(sm103_cu128.effective_fa, FlashAttentionVersion::Fa2WarpMma);

    let sm103_cu129 = NvrtcTargetResolver::resolve_for_nvrtc(103, 12, 9);
    assert_eq!(sm103_cu129.arch_flag, "--gpu-architecture=compute_103a");
    assert!(!sm103_cu129.clamped_by_toolkit);

    // Non-exact minor revisions (SM91, SM101, SM110, SM122) must never receive an 'a'-locked target.
    assert_eq!(
        NvrtcTargetResolver::resolve_for_nvrtc(101, 12, 8).arch_flag,
        "--gpu-architecture=compute_100"
    );
    assert_eq!(
        NvrtcTargetResolver::resolve_for_nvrtc(110, 12, 9).arch_flag,
        "--gpu-architecture=compute_103"
    );
    assert_eq!(
        NvrtcTargetResolver::resolve_for_nvrtc(122, 12, 9).arch_flag,
        "--gpu-architecture=compute_121"
    );
    assert_eq!(
        NvrtcTargetResolver::resolve_for_nvrtc(91, 12, 4).arch_flag,
        "--gpu-architecture=compute_90"
    );
    let sm90_cu118 = NvrtcTargetResolver::resolve_for_nvrtc(90, 11, 8);
    assert_eq!(sm90_cu118.arch_flag, "--gpu-architecture=compute_89");
    assert!(sm90_cu118.clamped_by_toolkit);
    assert_eq!(sm90_cu118.effective_fa, FlashAttentionVersion::Fa2WarpMma);

    // Exhaustive invariant: an architecture-locked 'a' target is ONLY valid on exact SM match.
    for (maj, min) in [(11, 8), (12, 0), (12, 4), (12, 8), (12, 9), (13, 2)] {
        for sm in 70u32..=135 {
            let res = NvrtcTargetResolver::resolve_for_nvrtc(sm, maj, min);
            if res.arch_flag.ends_with('a') {
                assert!(
                    !res.clamped_by_toolkit && res.resolved_sm == sm,
                    "NVRTC {maj}.{min} SM{sm} emitted arch-locked {} (resolved_sm={}, clamped={})",
                    res.arch_flag,
                    res.resolved_sm,
                    res.clamped_by_toolkit
                );
            }
        }
    }
}

fn pick_best_cuda_device() -> Option<Arc<CudaDevice>> {
    let devs = CudaDevice::enumerate_all().expect("CUDA enumeration should not fail");
    if devs.is_empty() {
        return None;
    }
    // Pick GPU with maximum free VRAM to stay maximally polite to co-resident workloads.
    devs.into_iter()
        .max_by_key(|d| d.memory_info().map(|(free, _)| free).unwrap_or(0))
}

fn f32_slice_as_bytes(s: &[f32]) -> &[u8] {
    // SAFETY: `f32` has no uninitialized padding bytes; read-only byte view matches exact length.
    unsafe { std::slice::from_raw_parts(s.as_ptr() as *const u8, std::mem::size_of_val(s)) }
}

fn f32_slice_as_bytes_mut(s: &mut [f32]) -> &mut [u8] {
    // SAFETY: `f32` accepts any bit pattern; mutable byte view matches exact length.
    unsafe { std::slice::from_raw_parts_mut(s.as_mut_ptr() as *mut u8, std::mem::size_of_val(s)) }
}

const VEC_ADD_CUDA_SRC: &str = r#"
extern "C" __global__ void vec_add_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ out,
    unsigned long long n
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i];
    }
}
"#;

const MXFP4_DEQUANT_CUDA_SRC: &str = r#"
__device__ __constant__ float FP4_E2M1_LUT[16] = {
    0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
   -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
};

__device__ __forceinline__ float decode_e8m0_pow2(unsigned char e) {
    if (e == 0x00) return __int_as_float(0x00400000);
    if (e == 0xFF) return __int_as_float(0x7FC00000);
    return __int_as_float(((unsigned int)e) << 23);
}

extern "C" __global__ void mxfp4_dequant_f32(
    const unsigned char* __restrict__ q_data,
    const unsigned char* __restrict__ scales,
    float* __restrict__ dst,
    unsigned long long num_blocks
) {
    unsigned long long tid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    unsigned long long total_bytes = num_blocks * 16ULL;
    if (tid < total_bytes) {
        unsigned long long blk = tid >> 4;
        unsigned char s_raw = scales[blk];
        unsigned char packed = q_data[tid];
        unsigned long long out_base = tid << 1;
        if (s_raw == 0xFF) {
            float nan_v = __int_as_float(0x7FC00000);
            dst[out_base] = nan_v;
            dst[out_base + 1] = nan_v;
        } else {
            float sf = decode_e8m0_pow2(s_raw);
            dst[out_base] = FP4_E2M1_LUT[packed & 0x0F] * sf;
            dst[out_base + 1] = FP4_E2M1_LUT[packed >> 4] * sf;
        }
    }
}
"#;

const GGUF_Q4_0_DEQUANT_CUDA_SRC: &str = r#"
__device__ __forceinline__ float decode_f16_le(unsigned char lo, unsigned char hi) {
    unsigned int bits = (unsigned int)lo | ((unsigned int)hi << 8);
    unsigned int sign32 = (bits & 0x8000u) << 16;
    unsigned int exp16 = (bits >> 10) & 0x1Fu;
    unsigned int mant16 = bits & 0x03FFu;
    if (exp16 != 0u && exp16 != 31u) {
        return __int_as_float(sign32 | ((exp16 + 112u) << 23) | (mant16 << 13));
    }
    if (exp16 == 0u) {
        if (mant16 == 0u) return __int_as_float(sign32);
        unsigned int lz = __clz(mant16) - 21u;
        unsigned int exp32 = 113u - lz;
        unsigned int frac32 = (mant16 << (lz + 13u)) & 0x007FFFFFu;
        return __int_as_float(sign32 | (exp32 << 23) | frac32);
    }
    if (mant16 == 0u) return __int_as_float(sign32 | 0x7F800000u);
    return __int_as_float(0x7FC00000u);
}

extern "C" __global__ void gguf_q4_0_dequant_f32(
    const unsigned char* __restrict__ blocks,
    float* __restrict__ dst,
    unsigned long long num_blocks
) {
    unsigned long long blk = blockIdx.x;
    unsigned int j = threadIdx.x; // 0..16
    if (blk < num_blocks && j < 16u) {
        const unsigned char* b = blocks + blk * 18ULL;
        float d = decode_f16_le(b[0], b[1]);
        unsigned char byte = b[2 + j];
        int q0 = (int)(byte & 0x0Fu) - 8;
        int q1 = (int)((byte >> 4) & 0x0Fu) - 8;
        unsigned long long out_base = blk * 32ULL;
        dst[out_base + j] = (float)q0 * d;
        dst[out_base + j + 16] = (float)q1 * d;
    }
}
"#;

#[test]
fn test_cuda_live_vec_add_mxfp4_and_gguf_q4_0() {
    let Some(dev) = pick_best_cuda_device() else {
        println!("No CUDA GPU available on this host; skipping live GPU test.");
        return;
    };

    let caps = dev.capabilities();
    let (free_b, total_b) = dev.memory_info().expect("cuMemGetInfo_v2");
    println!(
        "[SynOP Live GPU] Device: {} ({}, driver {}, SMs={}, VRAM free={:.1} / {:.1} MiB)",
        caps.device_name,
        caps.arch_name,
        caps.driver_version,
        caps.summary.multiprocessor_count,
        free_b as f64 / (1024.0 * 1024.0),
        total_b as f64 / (1024.0 * 1024.0),
    );
    assert!(caps.summary.compute_major >= 7);

    let stream = dev
        .create_stream(StreamPriority::High, StreamLeaseKind::Dedicated, None)
        .expect("create_stream");
    let ctx = ExecutionContext::default();

    // =========================================================================
    // 1. Real GPU Vector Add (N = 65,536 floats = 0.75 MiB total device buffers)
    // =========================================================================
    let n: usize = 65_536;
    let byte_len = n * 4;
    let host_a: Vec<f32> = (0..n).map(|i| (i as f32) * 0.25 - 100.0).collect();
    let host_b: Vec<f32> = (0..n).map(|i| ((i % 97) as f32) * 0.5 + 1.0).collect();
    let mut host_out = vec![0.0f32; n];

    let d_a = dev.allocate(byte_len, 256, AllocHint::device_local()).unwrap();
    let d_b = dev.allocate(byte_len, 256, AllocHint::device_local()).unwrap();
    let d_out = dev.allocate(byte_len, 256, AllocHint::device_local()).unwrap();

    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(f32_slice_as_bytes(&host_a), false),
        CopyEndpoint::device_buf(d_a.as_ref(), 0),
        byte_len,
    )
    .unwrap();
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(f32_slice_as_bytes(&host_b), false),
        CopyEndpoint::device_buf(d_b.as_ref(), 0),
        byte_len,
    )
    .unwrap();

    let vec_add_spec = KernelSpec::new(
        "vec_add_f32",
        "vec_add_f32",
        DeviceKind::CUDA,
        KernelSpec::FMT_CUDA_NVRTC_SRC,
        VEC_ADD_CUDA_SRC.as_bytes(),
    );
    let vec_add_k = dev.compile_kernel(&vec_add_spec).expect("NVRTC vec_add_f32");

    let grid = LaunchGrid::new_1d((n as u32).div_ceil(256), 256);
    let bufs: [&dyn DeviceBuffer; 3] = [d_a.as_ref(), d_b.as_ref(), d_out.as_ref()];
    let scalars = [n as u64];
    let args = KernelArgs::new(grid, &bufs, &scalars);

    // Warmup + timed launch
    dev.launch(stream.as_ref(), vec_add_k.as_ref(), &args, &ctx)
        .unwrap();
    let ev_start = dev
        .record_event(stream.as_ref(), EventFlags::ENABLE_TIMING)
        .unwrap();
    for _ in 0..100 {
        dev.launch(stream.as_ref(), vec_add_k.as_ref(), &args, &ctx)
            .unwrap();
    }
    let ev_end = dev
        .record_event(stream.as_ref(), EventFlags::ENABLE_TIMING)
        .unwrap();

    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::device_buf(d_out.as_ref(), 0),
        CopyEndpoint::host_slice_mut(f32_slice_as_bytes_mut(&mut host_out), false),
        byte_len,
    )
    .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();
    assert!(dev.query_event(&ev_end).unwrap());

    let ms_100 = dev.elapsed_ms(&ev_start, &ev_end).unwrap();
    let us_per_launch = (ms_100 * 1000.0) / 100.0;
    let bw_gbs = (3.0 * byte_len as f64) / ((ms_100 as f64 / 100.0) * 1e-3) / 1e9;
    println!(
        "[GPU vec_add_f32]      N={n} | {us_per_launch:>6.2} us/launch | {bw_gbs:>6.1} GB/s | VRAM=0.75 MiB"
    );

    for i in 0..n {
        assert_eq!(host_out[i], host_a[i] + host_b[i], "vec_add mismatch at {i}");
    }

    // =========================================================================
    // 2. Real GPU MXFP4 (E2M1 + E8M0) Dequant == synop-dtype CPU Oracle (0-ULP!)
    // =========================================================================
    let num_mx_blocks = n / 32;
    let src_f32: Vec<f32> = (0..n).map(|i| ((i as f32) * 0.0173).sin() * 5.0).collect();
    let mut mx_data = vec![0u8; num_mx_blocks * 16];
    let mut mx_scales = vec![F8E8M0FNU::ONE; num_mx_blocks];
    Mxfp4Codec::encode_blocks(&src_f32, &mut mx_data, &mut mx_scales, RoundingMode::NearestEven)
        .unwrap();
    let mx_scales_raw: Vec<u8> = mx_scales.iter().map(|s| s.to_bits()).collect();
    let mx_view =
        MicroscalingBlockView::new_mx(QuantScheme::Mxfp4E2M1, &mx_data, &mx_scales_raw).unwrap();
    let mut cpu_mx_dec = vec![0.0f32; n];
    Mxfp4Codec::decode_blocks(mx_view, &mut cpu_mx_dec).unwrap();

    let d_mx_q = dev
        .allocate(mx_data.len(), 256, AllocHint::device_local())
        .unwrap();
    let d_mx_s = dev
        .allocate(mx_scales_raw.len(), 256, AllocHint::device_local())
        .unwrap();
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(&mx_data, false),
        CopyEndpoint::device_buf(d_mx_q.as_ref(), 0),
        mx_data.len(),
    )
    .unwrap();
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(&mx_scales_raw, false),
        CopyEndpoint::device_buf(d_mx_s.as_ref(), 0),
        mx_scales_raw.len(),
    )
    .unwrap();

    let mx_k = dev
        .compile_kernel(&KernelSpec::new(
            "mxfp4_dequant_f32",
            "mxfp4_dequant_f32",
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            MXFP4_DEQUANT_CUDA_SRC.as_bytes(),
        ))
        .expect("NVRTC mxfp4_dequant_f32");

    let mx_grid = LaunchGrid::new_1d(((num_mx_blocks * 16) as u32).div_ceil(256), 256);
    let mx_bufs: [&dyn DeviceBuffer; 3] = [d_mx_q.as_ref(), d_mx_s.as_ref(), d_out.as_ref()];
    let mx_scalars = [num_mx_blocks as u64];
    let mx_args = KernelArgs::new(mx_grid, &mx_bufs, &mx_scalars);

    dev.launch(stream.as_ref(), mx_k.as_ref(), &mx_args, &ctx)
        .unwrap();
    let ev_mx0 = dev
        .record_event(stream.as_ref(), EventFlags::ENABLE_TIMING)
        .unwrap();
    for _ in 0..100 {
        dev.launch(stream.as_ref(), mx_k.as_ref(), &mx_args, &ctx)
            .unwrap();
    }
    let ev_mx1 = dev
        .record_event(stream.as_ref(), EventFlags::ENABLE_TIMING)
        .unwrap();
    let mut gpu_mx_dec = vec![0.0f32; n];
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::device_buf(d_out.as_ref(), 0),
        CopyEndpoint::host_slice_mut(f32_slice_as_bytes_mut(&mut gpu_mx_dec), false),
        byte_len,
    )
    .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();

    let mx_ms = dev.elapsed_ms(&ev_mx0, &ev_mx1).unwrap() / 100.0;
    let mx_gelem = (n as f64) / (mx_ms as f64 * 1e-3) / 1e9;
    println!(
        "[GPU MXFP4 dequant]    N={n} | {:>6.2} us/launch | {mx_gelem:>6.2} GElem/s | 0-ULP check...",
        mx_ms * 1000.0
    );
    for i in 0..n {
        assert_eq!(
            gpu_mx_dec[i].to_bits(),
            cpu_mx_dec[i].to_bits(),
            "MXFP4 GPU vs CPU bit mismatch at {i}: gpu={} cpu={}",
            gpu_mx_dec[i],
            cpu_mx_dec[i]
        );
    }

    // =========================================================================
    // 3. Real GPU GGUF Q4_0 (18B align(1)) Dequant == synop-dtype Oracle (0-ULP!)
    // =========================================================================
    let num_q4_blocks = n / 32;
    let mut q4_bytes = vec![0u8; num_q4_blocks * 18];
    GgufQ4_0Block::encode_slice(&src_f32, &mut q4_bytes, RoundingMode::NearestEven).unwrap();
    let mut cpu_q4_dec = vec![0.0f32; n];
    GgufQ4_0Block::decode_slice(&q4_bytes, &mut cpu_q4_dec).unwrap();

    let d_q4 = dev
        .allocate(q4_bytes.len(), 256, AllocHint::device_local())
        .unwrap();
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::host_slice(&q4_bytes, false),
        CopyEndpoint::device_buf(d_q4.as_ref(), 0),
        q4_bytes.len(),
    )
    .unwrap();

    let q4_k = dev
        .compile_kernel(&KernelSpec::new(
            "gguf_q4_0_dequant_f32",
            "gguf_q4_0_dequant_f32",
            DeviceKind::CUDA,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            GGUF_Q4_0_DEQUANT_CUDA_SRC.as_bytes(),
        ))
        .expect("NVRTC gguf_q4_0_dequant_f32");

    let q4_grid = LaunchGrid::new_1d(num_q4_blocks as u32, 16);
    let q4_bufs: [&dyn DeviceBuffer; 2] = [d_q4.as_ref(), d_out.as_ref()];
    let q4_scalars = [num_q4_blocks as u64];
    let q4_args = KernelArgs::new(q4_grid, &q4_bufs, &q4_scalars);

    dev.launch(stream.as_ref(), q4_k.as_ref(), &q4_args, &ctx)
        .unwrap();
    let ev_q40 = dev
        .record_event(stream.as_ref(), EventFlags::ENABLE_TIMING)
        .unwrap();
    for _ in 0..100 {
        dev.launch(stream.as_ref(), q4_k.as_ref(), &q4_args, &ctx)
            .unwrap();
    }
    let ev_q41 = dev
        .record_event(stream.as_ref(), EventFlags::ENABLE_TIMING)
        .unwrap();
    let mut gpu_q4_dec = vec![0.0f32; n];
    dev.copy_async(
        stream.as_ref(),
        CopyEndpoint::device_buf(d_out.as_ref(), 0),
        CopyEndpoint::host_slice_mut(f32_slice_as_bytes_mut(&mut gpu_q4_dec), false),
        byte_len,
    )
    .unwrap();
    dev.synchronize(stream.as_ref()).unwrap();

    let q4_ms = dev.elapsed_ms(&ev_q40, &ev_q41).unwrap() / 100.0;
    let q4_gelem = (n as f64) / (q4_ms as f64 * 1e-3) / 1e9;
    println!(
        "[GPU GGUF Q4_0 dequant] N={n} | {:>6.2} us/launch | {q4_gelem:>6.2} GElem/s | 0-ULP check...",
        q4_ms * 1000.0
    );
    for i in 0..n {
        assert_eq!(
            gpu_q4_dec[i].to_bits(),
            cpu_q4_dec[i].to_bits(),
            "GGUF Q4_0 GPU vs CPU bit mismatch at {i}: gpu={} cpu={}",
            gpu_q4_dec[i],
            cpu_q4_dec[i]
        );
    }

    dev.shutdown().unwrap();
}
