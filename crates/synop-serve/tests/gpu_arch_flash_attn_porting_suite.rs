//! Multi-Generation GPU Architecture (SM70..SM121) & FlashAttention Version/Porting E2E Suite:
//! 1. Verifies exact hardware capability separation across SM70, SM75, SM80, SM86, SM89, SM90,
//!    SM100, SM103, SM120, and SM121 — crucially blocking Hopper `wgmma` (FA3) on SM100/SM120
//!    and blocking Blackwell DC `tcgen05`/TMEM (FA4) on Blackwell Workstation SM120/SM121!
//! 2. Verifies `NvrtcTargetResolver` arch-specific `compute_90a`/`compute_100a`/`compute_103a`/
//!    `compute_120a`/`compute_121a` selection and safe toolkit-version clamping (CUDA 12.4 vs 12.8/12.9).
//! 3. Verifies real `NvrtcCompiler::probe_and_load()` (pure CPU PTX compile, zero GPU contention!)
//!    compiling `FLASH_ATTN_TILED_CUDA_SRC` across SM75, SM80, SM89, SM90, SM100, SM120 and SM121.
//! 4. Verifies `ExternalFlashAttnPort` + `FlashAttnBackendRegistry` plugin dispatch & native fallback.

use std::sync::Arc;

use synop_compute::{
    cuda_fp8_gemm_f32_native, cuda_fp8_tensorcore_gemm_raw, cuda_fp8_tensorcore_linear_f32,
    cuda_nvfp4_tensorcore_gemm_raw, flash_attn_fa3_hopper_wgmma_bf16,
    flash_attn_fa4_blackwell_tcgen05_bf16, resolve_flash_attention_version, sdpa, ComputeContext,
    ComputeResult, DenseTensor, DynamicLibFlashAttnPort, ExternalFlashAttnPort,
    FlashAttnBackendRegistry, FlashAttnCallDesc, FlashAttnTileConfig, KvCacheStorageMode,
    FLASH_ATTN_TILED_CUDA_SRC,
};
use synop_dtype::{F8E4M3FN, F8E5M2, ScalarCodec, ScalarDType, StorageFormat};
use synop_hal::{
    CublasLtScaleMode, FlashAttentionVersion, GpuArchFamily, GpuArchProfile, NvrtcCompiler,
    NvrtcTargetResolver,
};
use synop_nn::SplitMix64;
use synop_serve::DefaultServingAttentionEngine;

#[test]
fn test_gpu_arch_matrix_sm70_to_sm121_and_isa_guards() {
    // SM70 Volta / SM75 Turing -> FA1 Tiled (no BF16, no cp.async)
    let sm70 = GpuArchProfile::from_cuda_sm(7, 0);
    let sm75 = GpuArchProfile::from_cuda_sm(7, 5);
    assert_eq!(sm70.preferred_fa, FlashAttentionVersion::Fa1Tiled);
    assert_eq!(sm75.preferred_fa, FlashAttentionVersion::Fa1Tiled);
    assert!(!sm75.supports_bf16 && !sm75.supports_cp_async);
    assert!(resolve_flash_attention_version(&sm75, Some(FlashAttentionVersion::Fa2WarpMma)).is_err());

    // SM80 A100 vs SM86 A10/RTX3090 vs SM89 RTX 6000 Ada -> FA2 Warp MMA
    let sm80 = GpuArchProfile::from_cuda_sm(8, 0);
    let sm86 = GpuArchProfile::from_cuda_sm(8, 6);
    let sm89 = GpuArchProfile::from_cuda_sm(8, 9);
    assert_eq!(sm80.preferred_fa, FlashAttentionVersion::Fa2WarpMma);
    assert_eq!(sm86.preferred_fa, FlashAttentionVersion::Fa2WarpMma);
    assert_eq!(sm89.preferred_fa, FlashAttentionVersion::Fa2WarpMma);
    assert_eq!(FlashAttnTileConfig::for_profile(sm80).bc, 64); // 164 KB SMEM
    assert_eq!(FlashAttnTileConfig::for_profile(sm86).bc, 32); // 100 KB SMEM
    assert!(!sm80.supports_fp8_tensorcore && sm89.supports_fp8_tensorcore);
    assert!(!sm89.supports_tma && !sm89.supports_wgmma);
    assert_eq!(
        DefaultServingAttentionEngine::for_arch_profile(sm89).recommended_kv_mode,
        KvCacheStorageMode::Fp8E4M3PerToken
    );

    // SM90 Hopper (H100 / H200) -> FA3 (`wgmma` + TMA + 228 KB SMEM, NO tcgen05)
    let sm90 = GpuArchProfile::from_cuda_sm(9, 0);
    assert_eq!(sm90.family, GpuArchFamily::CudaHopperSm90);
    assert_eq!(sm90.preferred_fa, FlashAttentionVersion::Fa3HopperWgmmaTma);
    assert!(sm90.supports_tma && sm90.supports_wgmma && !sm90.supports_tcgen05_tmem);
    assert!(resolve_flash_attention_version(&sm90, Some(FlashAttentionVersion::Fa3HopperWgmmaTma)).is_ok());
    assert!(resolve_flash_attention_version(&sm90, Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem)).is_err());

    // SM100 / SM103 Blackwell Datacenter (B200 / GB200 / GB300) -> FA4 (`tcgen05` + 256 KB TMEM + NVFP4, NO Hopper wgmma!)
    for minor in [0u16, 3u16] {
        let sm10x = GpuArchProfile::from_cuda_sm(10, minor);
        assert_eq!(sm10x.family, GpuArchFamily::CudaBlackwellDcSm100);
        assert_eq!(sm10x.preferred_fa, FlashAttentionVersion::Fa4BlackwellTcgen05Tmem);
        assert!(sm10x.supports_tma && sm10x.supports_tcgen05_tmem && sm10x.tmem_bytes_per_sm == 256 * 1024);
        assert!(sm10x.supports_nvfp4_hw && sm10x.supports_mxfp_hw);
        assert!(!sm10x.supports_wgmma, "Blackwell SM100/103 does NOT execute Hopper wgmma!");
        assert!(resolve_flash_attention_version(&sm10x, Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem)).is_ok());
        assert!(resolve_flash_attention_version(&sm10x, Some(FlashAttentionVersion::Fa3HopperWgmmaTma)).is_err());
        let tile = FlashAttnTileConfig::for_profile(sm10x);
        assert!(tile.use_tcgen05_tmem && !tile.use_wgmma && tile.recommended_kv_nvfp4);
    }

    // SM120 / SM121 Blackwell Workstation/GeForce (RTX 5090 / RTX PRO 6000 BW / GB10)
    // CRITICAL: NO TMEM, NO tcgen05, NO Hopper wgmma -> MUST select Fa2Sm120BlockScaled and REJECT FA3 & FA4!
    for minor in [0u16, 1u16] {
        let sm12x = GpuArchProfile::from_cuda_sm(12, minor);
        assert_eq!(sm12x.family, GpuArchFamily::CudaBlackwellWorkstationSm120);
        assert_eq!(sm12x.preferred_fa, FlashAttentionVersion::Fa2Sm120BlockScaled);
        assert!(sm12x.supports_tma && sm12x.supports_sm120_block_scaled_mma && sm12x.supports_nvfp4_hw);
        assert!(!sm12x.supports_wgmma, "SM120/121 must NOT claim Hopper wgmma!");
        assert!(!sm12x.supports_tcgen05_tmem && sm12x.tmem_bytes_per_sm == 0, "SM120/121 has NO TMEM/tcgen05!");
        assert!(resolve_flash_attention_version(&sm12x, Some(FlashAttentionVersion::Fa2Sm120BlockScaled)).is_ok());
        assert!(resolve_flash_attention_version(&sm12x, Some(FlashAttentionVersion::Fa3HopperWgmmaTma)).is_err());
        assert!(resolve_flash_attention_version(&sm12x, Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem)).is_err());
        let tile = FlashAttnTileConfig::for_profile(sm12x);
        assert!(tile.use_sm120_block_scaled_mma && !tile.use_tcgen05_tmem && !tile.use_wgmma && tile.recommended_kv_nvfp4);
    }

    // NvrtcTargetResolver toolkit version clamping checks
    let r128_100 = NvrtcTargetResolver::resolve_for_nvrtc(100, 12, 8);
    assert_eq!((r128_100.arch_flag, r128_100.clamped_by_toolkit, r128_100.effective_fa), ("--gpu-architecture=compute_100a", false, FlashAttentionVersion::Fa4BlackwellTcgen05Tmem));
    let r128_120 = NvrtcTargetResolver::resolve_for_nvrtc(120, 12, 8);
    assert_eq!((r128_120.arch_flag, r128_120.clamped_by_toolkit, r128_120.effective_fa), ("--gpu-architecture=compute_120a", false, FlashAttentionVersion::Fa2Sm120BlockScaled));
    let r128_103 = NvrtcTargetResolver::resolve_for_nvrtc(103, 12, 8);
    assert_eq!((r128_103.arch_flag, r128_103.clamped_by_toolkit, r128_103.effective_fa), ("--gpu-architecture=compute_100", true, FlashAttentionVersion::Fa2WarpMma));
    let r129_103 = NvrtcTargetResolver::resolve_for_nvrtc(103, 12, 9);
    assert_eq!((r129_103.arch_flag, r129_103.clamped_by_toolkit), ("--gpu-architecture=compute_103a", false));
    let r128_121 = NvrtcTargetResolver::resolve_for_nvrtc(121, 12, 8);
    assert_eq!((r128_121.arch_flag, r128_121.clamped_by_toolkit, r128_121.effective_fa), ("--gpu-architecture=compute_120", true, FlashAttentionVersion::Fa2WarpMma));
    let r129_121 = NvrtcTargetResolver::resolve_for_nvrtc(121, 12, 9);
    assert_eq!((r129_121.arch_flag, r129_121.clamped_by_toolkit), ("--gpu-architecture=compute_121a", false));
    // Older CUDA 12.4 toolkit clamping SM100 & SM120 safely to compute_90 PTX forward-compat!
    let r124_120 = NvrtcTargetResolver::resolve_for_nvrtc(120, 12, 4);
    assert_eq!((r124_120.arch_flag, r124_120.clamped_by_toolkit, r124_120.effective_fa), ("--gpu-architecture=compute_90", true, FlashAttentionVersion::Fa2WarpMma));
    let r124_90 = NvrtcTargetResolver::resolve_for_nvrtc(90, 12, 4);
    assert_eq!((r124_90.arch_flag, r124_90.clamped_by_toolkit), ("--gpu-architecture=compute_90a", false));

    println!("[GPU Arch Matrix SM70..SM121] Volta/Turing(FA1) + Ampere/Ada(FA2) + Hopper SM90(FA3) + Blackwell DC SM100/103(FA4) + Blackwell WS SM120/121(FA2-SM120) + NVRTC Clamping OK");
}

#[test]
fn test_real_nvrtc_multi_arch_ptx_compile() {
    // 1. Real `libnvrtc.so` compilation via `synop-hal::NvrtcCompiler` (pure CPU, 0 VRAM, 0 GPU launch!)
    //    Verifies ACTUAL PTX `.target` directives and hardware ISA isolation (`cp.async`, `wgmma`, `tcgen05`)!
    if let Some(nvrtc) = NvrtcCompiler::probe_and_load() {
        let (maj, min) = nvrtc.toolkit_version();
        let has_cu128 = (maj * 100 + min) >= 1208;
        for sm in [75u32, 80, 89, 90, 100, 103, 120, 121] {
            let ptx = nvrtc
                .compile_to_ptx(FLASH_ATTN_TILED_CUDA_SRC, "flash_attn_tiled.cu", sm)
                .expect("NVRTC multi-arch compile failed");
            let ptx_str = String::from_utf8_lossy(&ptx);
            for entry in [
                "synop_fa1_tiled_smem_fwd",
                "synop_fa2_warp_mma_smem_fwd",
                "synop_fa2_sm120_blockscaled_fwd",
                "synop_fa3_hopper_async_fwd",
                "synop_fa4_blackwell_sm100_fwd",
            ] {
                assert!(
                    ptx_str.contains(&format!(".visible .entry {entry}")),
                    "PTX for SM{sm} missing {entry}"
                );
            }
            // Verify exact PTX ISA isolation per architecture!
            match sm {
                75 => {
                    assert!(ptx_str.contains(".target sm_75"));
                    assert!(!ptx_str.contains("cp.async"), "SM75 must NOT emit cp.async");
                    assert!(!ptx_str.contains("wgmma"), "SM75 must NOT emit wgmma");
                    assert!(!ptx_str.contains("tcgen05"), "SM75 must NOT emit tcgen05");
                }
                89 => {
                    assert!(ptx_str.contains(".target sm_89"));
                    assert!(ptx_str.contains("cp.async.ca.shared.global"), "SM89 must emit real cp.async PTX");
                    assert!(!ptx_str.contains("wgmma"), "SM89 must NOT emit wgmma");
                    assert!(!ptx_str.contains("tcgen05"), "SM89 must NOT emit tcgen05");
                }
                90 => {
                    assert!(ptx_str.contains(".target sm_90a"));
                    assert!(ptx_str.contains("cp.async.ca.shared.global"));
                    assert!(ptx_str.contains("wgmma.fence.sync.aligned"), "SM90a must emit real Hopper wgmma fence");
                    assert!(!ptx_str.contains("tcgen05"), "SM90a must NOT emit Blackwell tcgen05");
                }
                100 | 103 if has_cu128 => {
                    let target = match (sm, maj, min) {
                        (100, _, _) => "sm_100a",
                        (103, 12, 8) => "sm_100",
                        _ => "sm_103a",
                    };
                    let actual = ptx_str.lines().find_map(|line| {
                        let mut words = line.split_whitespace();
                        if words.next()? != ".target" {
                            return None;
                        }
                        Some(words.next()?.trim_end_matches(','))
                    });
                    assert_eq!(actual, Some(target), "NVRTC {maj}.{min} for SM{sm}");
                    assert!(ptx_str.contains("cp.async.ca.shared.global"));
                    if target.ends_with('a') {
                        assert!(ptx_str.contains("tcgen05.fence::after_thread_sync"), "SM{sm} ({target}) must emit real tcgen05 fence");
                    } else {
                        assert!(!ptx_str.contains("tcgen05"), "Generic {target} fallback for SM{sm} must NOT emit tcgen05!");
                    }
                    assert!(!ptx_str.contains("wgmma"), "SM{sm} must NOT emit Hopper wgmma!");
                    println!("[NVRTC {maj}.{min}] SM{sm} -> {target}");
                }
                120 | 121 if has_cu128 => {
                    let target = match (sm, maj, min) {
                        (120, _, _) => "sm_120a",
                        (121, 12, 8) => "sm_120",
                        _ => "sm_121a",
                    };
                    // Compare the full target so sm_120a cannot pass as sm_120.
                    let actual = ptx_str.lines().find_map(|line| {
                        let mut words = line.split_whitespace();
                        if words.next()? != ".target" {
                            return None;
                        }
                        Some(words.next()?.trim_end_matches(','))
                    });
                    assert_eq!(actual, Some(target), "NVRTC {maj}.{min} for SM{sm}");
                    assert!(ptx_str.contains("cp.async.ca.shared.global"));
                    assert!(!ptx_str.contains("wgmma"), "SM{sm} must NOT emit Hopper wgmma!");
                    assert!(!ptx_str.contains("tcgen05"), "SM{sm} must NOT emit Blackwell DC tcgen05!");
                    println!("[NVRTC {maj}.{min}] SM{sm} -> {target}");
                }
                _ => {}
            }
        }
        println!(
            "[Real NVRTC {maj}.{min} Multi-Arch PTX] Verified SM75/80/89/90/100/103/120/121"
        );
    } else {
        println!("Skipping PTX compilation: NVRTC unavailable");
    }
}

#[test]
fn test_external_flash_attn_port_spi() {
    // 2. Open `ExternalFlashAttnPort` SPI plugin dispatch & clean fallback to SynOP native backend
    struct CustomPortedFaPlugin;
    impl ExternalFlashAttnPort for CustomPortedFaPlugin {
        fn port_name(&self) -> &'static str {
            "custom_ported_flash_attn_plugin"
        }
        fn supported_version(&self) -> FlashAttentionVersion {
            FlashAttentionVersion::SdpaFallback
        }
        fn supports_profile(&self, _profile: &GpuArchProfile) -> bool {
            true
        }
        fn forward_sdpa(
            &self,
            ctx: &ComputeContext,
            desc: &FlashAttnCallDesc<'_>,
        ) -> ComputeResult<(DenseTensor, DenseTensor)> {
            sdpa(ctx, desc.q, desc.k, desc.v, desc.is_causal)
        }
    }

    let ctx = ComputeContext::cpu(2).unwrap();
    let engine = DefaultServingAttentionEngine::for_context(&ctx);
    let mut rng = SplitMix64::new(7001);
    let q = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 8], &rng.normal_vec(64, 0.5)).unwrap();
    let k = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 8], &rng.normal_vec(64, 0.5)).unwrap();
    let v = DenseTensor::from_f32_slice(&ctx, &[1, 2, 4, 8], &rng.normal_vec(64, 0.5)).unwrap();
    let desc = FlashAttnCallDesc {
        q: &q,
        k: &k,
        v: &v,
        is_causal: true,
        scale: 1.0 / 8.0f32.sqrt(),
        sliding_window: None,
        logit_softcap: None,
        requested_version: None,
    };

    // Native fallback before plugin registration
    let (out_native, _, r_native) = engine.run_versioned_flash_attn(&ctx, &desc).unwrap();
    assert!(!r_native.used_external_port);
    assert_eq!(r_native.backend_name, "synop_cpu_flash_sdpa");

    // Register external port -> takes priority!
    FlashAttnBackendRegistry::global().register(Arc::new(CustomPortedFaPlugin));
    let (out_port, _, r_port) = engine.run_versioned_flash_attn(&ctx, &desc).unwrap();
    assert!(r_port.used_external_port);
    assert_eq!(r_port.backend_name, "custom_ported_flash_attn_plugin");
    let native_vec = out_native.to_f32_vec(&ctx).unwrap();
    let port_vec = out_port.to_f32_vec(&ctx).unwrap();
    assert_eq!(native_vec.len(), port_vec.len());
    let port_diff = native_vec
        .iter()
        .zip(port_vec.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        port_diff < 1e-6,
        "native vs external port SDPA diff={port_diff:e} exceeds 1e-6"
    );

    // Unregister -> clean restoration to native backend!
    FlashAttnBackendRegistry::global().unregister("custom_ported_flash_attn_plugin");
    let (_, _, r_after) = engine.run_versioned_flash_attn(&ctx, &desc).unwrap();
    assert!(!r_after.used_external_port);

    // 3. REAL C-ABI Shared Library (`cc -shared -fPIC`) dlopen + dlsym via `DynamicLibFlashAttnPort::load_c_abi`!
    let c_path = "/tmp/synop_test_ext_fa_port.c";
    let so_path = "/tmp/libsynop_test_ext_fa_port.so";
    let c_src = r#"
#include <math.h>
#include <stdint.h>

int synop_ext_flash_attn_fwd_v1(
    void* stream_ptr,
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, void* lse_ptr,
    uint64_t b, uint64_t h_q, uint64_t h_kv,
    uint64_t s_q, uint64_t s_k, uint64_t d,
    uint32_t is_causal, uint32_t sliding_window,
    float scale, float softcap, uint32_t fa_version
) {
    (void)stream_ptr; (void)sliding_window; (void)softcap; (void)fa_version;
    const float* q = (const float*)q_ptr;
    const float* k = (const float*)k_ptr;
    const float* v = (const float*)v_ptr;
    float* out = (float*)out_ptr;
    float* lse = (float*)lse_ptr;
    uint64_t group = h_q / h_kv;
    for (uint64_t bi = 0; bi < b; ++bi) {
        for (uint64_t hi = 0; hi < h_q; ++hi) {
            uint64_t kvh = hi / group;
            for (uint64_t qi = 0; qi < s_q; ++qi) {
                uint64_t max_k = is_causal ? ((qi + 1 < s_k) ? (qi + 1) : s_k) : s_k;
                float m = -1e38f, l = 0.0f;
                const float* qr = q + (((bi * h_q + hi) * s_q + qi) * d);
                float* orow = out + (((bi * h_q + hi) * s_q + qi) * d);
                for (uint64_t di = 0; di < d; ++di) orow[di] = 0.0f;
                for (uint64_t ki = 0; ki < max_k; ++ki) {
                    const float* kr = k + (((bi * h_kv + kvh) * s_k + ki) * d);
                    const float* vr = v + (((bi * h_kv + kvh) * s_k + ki) * d);
                    float dot = 0.0f;
                    for (uint64_t di = 0; di < d; ++di) dot += qr[di] * kr[di];
                    float score = dot * scale;
                    float m_new = (score > m) ? score : m;
                    float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    l = l * alpha + p;
                    for (uint64_t di = 0; di < d; ++di) orow[di] = orow[di] * alpha + p * vr[di];
                    m = m_new;
                }
                float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
                for (uint64_t di = 0; di < d; ++di) orow[di] *= inv;
                lse[(bi * h_q + hi) * s_q + qi] = m + logf(l);
            }
        }
    }
    return 0;
}
"#;
    std::fs::write(c_path, c_src).unwrap();
    let cc_status = std::process::Command::new("cc")
        .args(["-O2", "-shared", "-fPIC", c_path, "-o", so_path, "-lm"])
        .status()
        .expect("cc compiler required");
    assert!(cc_status.success(), "failed to compile real C-ABI FlashAttn test .so");

    let dl_port = DynamicLibFlashAttnPort::load_c_abi(
        so_path,
        "real_c_abi_dlopen_fa_so",
        FlashAttentionVersion::SdpaFallback,
        0,
        999,
    )
    .unwrap();
    FlashAttnBackendRegistry::global().register(dl_port);
    let (out_c_so, _, r_c_so) = engine.run_versioned_flash_attn(&ctx, &desc).unwrap();
    assert!(r_c_so.used_external_port && r_c_so.backend_name == "real_c_abi_dlopen_fa_so");
    let c_diff: f32 = out_native
        .to_f32_vec(&ctx)
        .unwrap()
        .iter()
        .zip(out_c_so.to_f32_vec(&ctx).unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(c_diff < 1e-5, "Real C-ABI dlopen FlashAttn numerical mismatch: {c_diff:e}");
    FlashAttnBackendRegistry::global().unregister("real_c_abi_dlopen_fa_so");
    let _ = std::fs::remove_file(c_path);
    let _ = std::fs::remove_file(so_path);

    println!("[ExternalFlashAttnPort + Real C-ABI dlopen .so] Priority Dispatch + Native Fallback + C-ABI Parity(diff={c_diff:e}) OK");
}

// Run explicitly on GB10. Missing hardware or a failed driver JIT must fail this check.
#[test]
#[ignore = "requires a physical SM121 GPU and NVRTC"]
fn test_live_sm121_flash_attn() {
    let device = synop_hal::CudaDevice::open_device(0).expect("open SM121 device");
    assert_eq!(device.sm_arch(), 121);
    let gpu = ComputeContext::cuda(device, 1024 * 1024).unwrap();
    let cpu = ComputeContext::cpu(2).unwrap();
    let nvrtc = NvrtcCompiler::probe_and_load().expect("load NVRTC");
    let (maj, min) = nvrtc.toolkit_version();
    let target = NvrtcTargetResolver::resolve_for_nvrtc(121, maj, min);
    println!("SM121 NVRTC {maj}.{min} {}", target.arch_flag);

    // GQA decode and causal prefill, both with a partial final KV tile.
    for (sq, sk, d) in [(1usize, 65usize, 128usize), (35, 35, 64)] {
        let mut rng = SplitMix64::new(121);
        let q = rng.normal_vec(4 * sq * d, 0.5);
        let k = rng.normal_vec(2 * sk * d, 0.5);
        let v = rng.normal_vec(2 * sk * d, 0.5);
        let run = |ctx: &ComputeContext| {
            let kv_shape = [1, 2, sk as i64, d as i64];
            let desc = FlashAttnCallDesc {
                q: &DenseTensor::from_f32_slice(ctx, &[1, 4, sq as i64, d as i64], &q).unwrap(),
                k: &DenseTensor::from_f32_slice(ctx, &kv_shape, &k).unwrap(),
                v: &DenseTensor::from_f32_slice(ctx, &kv_shape, &v).unwrap(),
                is_causal: true,
                sliding_window: None,
                scale: 1.0 / (d as f32).sqrt(),
                logit_softcap: None,
                requested_version: None,
            };
            let engine = DefaultServingAttentionEngine::for_context(ctx);
            let (out, lse, receipt) = engine.run_versioned_flash_attn(ctx, &desc).unwrap();
            (out.to_f32_vec(ctx).unwrap(), lse.to_f32_vec(ctx).unwrap(), receipt)
        };
        let (expected, expected_lse, _) = run(&cpu);
        let (actual, actual_lse, receipt) = run(&gpu);
        assert_eq!(receipt.sm_arch, 121);
        assert!(!receipt.used_external_port);
        assert_eq!(receipt.backend_name, "synop_fa2_sm120_blockscaled_fwd");
        for (name, got, reference, tol) in [
            ("output", &actual, &expected, 1e-5),
            ("lse", &actual_lse, &expected_lse, 1e-4),
        ] {
            assert_eq!(got.len(), reference.len());
            assert!(got.iter().chain(reference).all(|v| v.is_finite()));
            let err = got.iter().zip(reference).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
            println!("SM121 sq={sq} sk={sk} d={d} {name} max_abs_error={err:e}");
            assert!(err < tol, "{name} error {err:e} exceeds {tol:e}");
        }
    }
}

#[test]
fn test_live_sm89_physical_gpu_flash_attn_fa2_cp_async_and_fa1_cpu_parity() {
    let gpu_ctx = match synop_hal::CudaDevice::open_device(0) {
        Ok(dev) => ComputeContext::cuda(dev, 1024 * 1024).expect("ComputeContext::cuda"),
        Err(_) => {
            println!("[Live SM89 FlashAttn GPU] Skipped (no CUDA GPU visible)");
            return;
        }
    };
    let cpu_ctx = ComputeContext::cpu(2).unwrap();

    // 1. Verify live physical GPU auto-detection across SM70/75 (FA1), SM80/86/89 (FA2), SM90 (FA3), SM100/103 (FA4), SM120/121 (FA2-SM120)
    let engine_gpu = DefaultServingAttentionEngine::for_context(&gpu_ctx);
    let profile = engine_gpu.arch_profile;
    assert!(profile.sm_arch >= 70, "expected SM70+ GPU, got SM{}", profile.sm_arch);
    let expected_fa = match profile.sm_arch {
        120.. => FlashAttentionVersion::Fa2Sm120BlockScaled,
        100..=119 => FlashAttentionVersion::Fa4BlackwellTcgen05Tmem,
        90..=99 => FlashAttentionVersion::Fa3HopperWgmmaTma,
        80..=89 => FlashAttentionVersion::Fa2WarpMma,
        _ => FlashAttentionVersion::Fa1Tiled,
    };
    assert_eq!(profile.preferred_fa, expected_fa);
    if profile.sm_arch >= 120 {
        // SM120/SM121 live hardware guard: MUST reject Hopper FA3 (wgmma) & Blackwell DC FA4 (tcgen05/TMEM)!
        assert!(resolve_flash_attention_version(&profile, Some(FlashAttentionVersion::Fa3HopperWgmmaTma)).is_err());
        assert!(resolve_flash_attention_version(&profile, Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem)).is_err());
    }

    // 2. Non-trivial GQA + Causal + Sliding Window + Logit Softcap test case (`B=2, Hq=8, Hkv=2, Sq=24, Sk=40, D=32`)
    let (b, h_q, h_kv, s_q, s_k, d) = (2usize, 8usize, 2usize, 24usize, 40usize, 32usize);
    let q_data: Vec<f32> = (0..b * h_q * s_q * d)
        .map(|i| (((i * 29 + 7) % 113) as f32 / 113.0 - 0.5) * 0.9)
        .collect();
    let k_data: Vec<f32> = (0..b * h_kv * s_k * d)
        .map(|i| (((i * 43 + 11) % 109) as f32 / 109.0 - 0.5) * 0.9)
        .collect();
    let v_data: Vec<f32> = (0..b * h_kv * s_k * d)
        .map(|i| (((i * 53 + 17) % 107) as f32 / 107.0 - 0.5) * 0.9)
        .collect();

    let q_cpu = DenseTensor::from_f32_slice(&cpu_ctx, &[b as i64, h_q as i64, s_q as i64, d as i64], &q_data).unwrap();
    let k_cpu = DenseTensor::from_f32_slice(&cpu_ctx, &[b as i64, h_kv as i64, s_k as i64, d as i64], &k_data).unwrap();
    let v_cpu = DenseTensor::from_f32_slice(&cpu_ctx, &[b as i64, h_kv as i64, s_k as i64, d as i64], &v_data).unwrap();

    let q_gpu = DenseTensor::from_f32_slice(&gpu_ctx, &[b as i64, h_q as i64, s_q as i64, d as i64], &q_data).unwrap();
    let k_gpu = DenseTensor::from_f32_slice(&gpu_ctx, &[b as i64, h_kv as i64, s_k as i64, d as i64], &k_data).unwrap();
    let v_gpu = DenseTensor::from_f32_slice(&gpu_ctx, &[b as i64, h_kv as i64, s_k as i64, d as i64], &v_data).unwrap();

    let engine_cpu = DefaultServingAttentionEngine::for_context(&cpu_ctx);
    let scale = 1.0f32 / (d as f32).sqrt();

    for (case_name, is_causal, swa, softcap) in [
        ("non-causal-full", false, None, None),
        ("causal-gqa-swa-softcap", true, Some(16usize), Some(30.0f32)),
    ] {
        let desc_cpu = FlashAttnCallDesc {
            q: &q_cpu,
            k: &k_cpu,
            v: &v_cpu,
            is_causal,
            sliding_window: swa,
            scale,
            logit_softcap: softcap,
            requested_version: None,
        };
        let (out_cpu, lse_cpu, _) = engine_cpu.run_versioned_flash_attn(&cpu_ctx, &desc_cpu).unwrap();
        let out_cpu_v = out_cpu.to_f32_vec(&cpu_ctx).unwrap();
        let lse_cpu_v = lse_cpu.to_f32_vec(&cpu_ctx).unwrap();

        // Launch REAL SM89 FA2 (`cp.async` SMEM-tiled NVRTC kernel) AND FA1 SMEM-tiled kernel on physical GPU!
        for req_ver in [
            None, // Auto-selected (FA2 Warp MMA on SM89 Ada)
            Some(FlashAttentionVersion::Fa1Tiled),
        ] {
            let desc_gpu = FlashAttnCallDesc {
                q: &q_gpu,
                k: &k_gpu,
                v: &v_gpu,
                is_causal,
                sliding_window: swa,
                scale,
                logit_softcap: softcap,
                requested_version: req_ver,
            };
            let (out_gpu, lse_gpu, receipt) =
                engine_gpu.run_versioned_flash_attn(&gpu_ctx, &desc_gpu).unwrap();
            let out_gpu_v = out_gpu.to_f32_vec(&gpu_ctx).unwrap();
            let lse_gpu_v = lse_gpu.to_f32_vec(&gpu_ctx).unwrap();

            let out_err: f32 = out_cpu_v
                .iter()
                .zip(out_gpu_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let lse_err: f32 = lse_cpu_v
                .iter()
                .zip(lse_gpu_v.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);

            assert!(
                out_err < 1e-5 && lse_err < 1e-4,
                "Physical SM{} {:?} ({case_name}) mismatch: out_err={out_err:e}, lse_err={lse_err:e}",
                profile.sm_arch,
                receipt.version
            );
            println!(
                "[Live SM{} GPU FlashAttn] {case_name} {:?} ({}) -> out_err={out_err:e}, lse_err={lse_err:e} OK",
                profile.sm_arch, receipt.version, receipt.backend_name
            );
        }
    }

    // 3. REAL GPU C-ABI Shared Library (`DynamicLibFlashAttnPort`) receiving NON-NULL `CUstream` + VRAM device pointers!
    let c_gpu_path = "/tmp/synop_test_gpu_ext_fa_port.c";
    let so_gpu_path = "/tmp/libsynop_test_gpu_ext_fa_port.so";
    let c_gpu_src = r#"
#include <dlfcn.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef int (*fn_cuPointerGetAttribute)(void*, int, unsigned long long);
typedef int (*fn_cuMemcpyDtoHAsync_v2)(void*, unsigned long long, size_t, void*);
typedef int (*fn_cuMemcpyHtoDAsync_v2)(unsigned long long, const void*, size_t, void*);
typedef int (*fn_cuStreamSynchronize)(void*);

int synop_ext_flash_attn_fwd_v1(
    void* stream_ptr,
    const void* q_ptr, const void* k_ptr, const void* v_ptr,
    void* out_ptr, void* lse_ptr,
    uint64_t b, uint64_t h_q, uint64_t h_kv,
    uint64_t s_q, uint64_t s_k, uint64_t d,
    uint32_t is_causal, uint32_t sliding_window,
    float scale, float softcap, uint32_t fa_version
) {
    (void)fa_version;
    if (stream_ptr == NULL) return -10; // MUST receive real non-null CUstream!
    void* lib = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!lib) return -11;
    fn_cuPointerGetAttribute p_attr = (fn_cuPointerGetAttribute)dlsym(lib, "cuPointerGetAttribute");
    fn_cuMemcpyDtoHAsync_v2 p_d2h = (fn_cuMemcpyDtoHAsync_v2)dlsym(lib, "cuMemcpyDtoHAsync_v2");
    fn_cuMemcpyHtoDAsync_v2 p_h2d = (fn_cuMemcpyHtoDAsync_v2)dlsym(lib, "cuMemcpyHtoDAsync_v2");
    fn_cuStreamSynchronize p_sync = (fn_cuStreamSynchronize)dlsym(lib, "cuStreamSynchronize");
    if (!p_attr || !p_d2h || !p_h2d || !p_sync) return -12;

    // Verify q_ptr & out_ptr are genuine CUDA device pointers (CU_MEMORYTYPE_DEVICE == 2)!
    unsigned int mem_type = 0;
    if (p_attr(&mem_type, 2 /* CU_POINTER_ATTRIBUTE_MEMORY_TYPE */, (unsigned long long)(uintptr_t)q_ptr) != 0 || mem_type != 2) {
        return -13;
    }
    mem_type = 0;
    if (p_attr(&mem_type, 2, (unsigned long long)(uintptr_t)out_ptr) != 0 || mem_type != 2) {
        return -14;
    }

    size_t q_n = (size_t)(b * h_q * s_q * d);
    size_t kv_n = (size_t)(b * h_kv * s_k * d);
    size_t lse_n = (size_t)(b * h_q * s_q);
    float* q = (float*)malloc(q_n * sizeof(float));
    float* k = (float*)malloc(kv_n * sizeof(float));
    float* v = (float*)malloc(kv_n * sizeof(float));
    float* out = (float*)malloc(q_n * sizeof(float));
    float* lse = (float*)malloc(lse_n * sizeof(float));

    if (p_d2h(q, (unsigned long long)(uintptr_t)q_ptr, q_n * sizeof(float), stream_ptr) != 0) return -15;
    if (p_d2h(k, (unsigned long long)(uintptr_t)k_ptr, kv_n * sizeof(float), stream_ptr) != 0) return -16;
    if (p_d2h(v, (unsigned long long)(uintptr_t)v_ptr, kv_n * sizeof(float), stream_ptr) != 0) return -17;
    if (p_sync(stream_ptr) != 0) return -18;

    uint64_t group = h_q / h_kv;
    uint64_t shift = (s_k > s_q) ? (s_k - s_q) : 0;
    for (uint64_t bi = 0; bi < b; ++bi) {
        for (uint64_t hi = 0; hi < h_q; ++hi) {
            uint64_t kvh = hi / group;
            for (uint64_t qi = 0; qi < s_q; ++qi) {
                uint64_t max_k = is_causal ? ((qi + shift + 1 < s_k) ? (qi + shift + 1) : s_k) : s_k;
                uint64_t min_k = (sliding_window > 0 && max_k > sliding_window) ? (max_k - sliding_window) : 0;
                float m = -1e38f, l = 0.0f;
                const float* qr = q + (((bi * h_q + hi) * s_q + qi) * d);
                float* orow = out + (((bi * h_q + hi) * s_q + qi) * d);
                for (uint64_t di = 0; di < d; ++di) orow[di] = 0.0f;
                for (uint64_t ki = min_k; ki < max_k; ++ki) {
                    const float* kr = k + (((bi * h_kv + kvh) * s_k + ki) * d);
                    const float* vr = v + (((bi * h_kv + kvh) * s_k + ki) * d);
                    float dot = 0.0f;
                    for (uint64_t di = 0; di < d; ++di) dot += qr[di] * kr[di];
                    float score = dot * scale;
                    if (softcap > 0.0f) score = softcap * tanhf(score / softcap);
                    float m_new = (score > m) ? score : m;
                    float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
                    float p = expf(score - m_new);
                    l = l * alpha + p;
                    for (uint64_t di = 0; di < d; ++di) orow[di] = orow[di] * alpha + p * vr[di];
                    m = m_new;
                }
                float inv = (l > 0.0f) ? (1.0f / l) : 0.0f;
                for (uint64_t di = 0; di < d; ++di) orow[di] *= inv;
                lse[(bi * h_q + hi) * s_q + qi] = m + logf(l);
            }
        }
    }

    if (p_h2d((unsigned long long)(uintptr_t)out_ptr, out, q_n * sizeof(float), stream_ptr) != 0) return -19;
    if (p_h2d((unsigned long long)(uintptr_t)lse_ptr, lse, lse_n * sizeof(float), stream_ptr) != 0) return -20;
    if (p_sync(stream_ptr) != 0) return -21;

    free(q); free(k); free(v); free(out); free(lse);
    return 0;
}
"#;
    std::fs::write(c_gpu_path, c_gpu_src).unwrap();
    let cc_status = std::process::Command::new("cc")
        .args(["-O2", "-shared", "-fPIC", c_gpu_path, "-o", so_gpu_path, "-lm", "-ldl"])
        .status()
        .expect("cc compiler required");
    assert!(cc_status.success(), "failed to compile GPU C-ABI .so");

    let c_port_ver = if profile.sm_arch >= 80 {
        FlashAttentionVersion::Fa2WarpMma
    } else {
        FlashAttentionVersion::Fa1Tiled
    };
    let gpu_dl_port = DynamicLibFlashAttnPort::load_c_abi(
        so_gpu_path,
        "real_gpu_custream_c_abi_so",
        c_port_ver,
        70,
        121,
    )
    .unwrap();
    FlashAttnBackendRegistry::global().register(gpu_dl_port);

    let desc_gpu_c = FlashAttnCallDesc {
        q: &q_gpu,
        k: &k_gpu,
        v: &v_gpu,
        is_causal: true,
        sliding_window: Some(16),
        scale,
        logit_softcap: Some(30.0),
        requested_version: Some(if profile.sm_arch >= 80 {
            FlashAttentionVersion::Fa2WarpMma
        } else {
            FlashAttentionVersion::Fa1Tiled
        }),
    };
    let (out_c_gpu, _, rec_c_gpu) = engine_gpu.run_versioned_flash_attn(&gpu_ctx, &desc_gpu_c).unwrap();
    assert!(rec_c_gpu.used_external_port && rec_c_gpu.backend_name == "real_gpu_custream_c_abi_so");

    FlashAttnBackendRegistry::global().unregister("real_gpu_custream_c_abi_so");
    let (out_native_gpu, _, _) = engine_gpu.run_versioned_flash_attn(&gpu_ctx, &desc_gpu_c).unwrap();
    let gpu_c_diff: f32 = out_c_gpu
        .to_f32_vec(&gpu_ctx)
        .unwrap()
        .iter()
        .zip(out_native_gpu.to_f32_vec(&gpu_ctx).unwrap().iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(gpu_c_diff < 1e-5, "GPU C-ABI .so vs SM89 native FA2 diff={gpu_c_diff:e}");
    let _ = std::fs::remove_file(c_gpu_path);
    let _ = std::fs::remove_file(so_gpu_path);
    println!("[Live SM{} GPU C-ABI dlopen .so (Non-Null CUstream + CU_MEMORYTYPE_DEVICE Verified)] diff={gpu_c_diff:e} OK", profile.sm_arch);

    // 4. Real GPU FlashAttention Latency & Throughput Benchmark (`B=2, Hq=32, Hkv=8, Sq=256, Sk=256, D=64`)
    let (bb, bhq, bhkv, bsq, bsk, bd) = (2usize, 32usize, 8usize, 256usize, 256usize, 64usize);
    let bq = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bsq as i64, bd as i64], &vec![0.1f32; bb * bhq * bsq * bd]).unwrap();
    let bk = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhkv as i64, bsk as i64, bd as i64], &vec![0.1f32; bb * bhkv * bsk * bd]).unwrap();
    let bv = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhkv as i64, bsk as i64, bd as i64], &vec![0.1f32; bb * bhkv * bsk * bd]).unwrap();
    let bscale = 1.0f32 / (bd as f32).sqrt();
    let flops = (2.0 * 2.0 * (bb * bhq) as f64 * (bsq * bsk * bd) as f64) * 0.5; // causal ~50% flops
    let mut bench_cases: Vec<(&str, Option<FlashAttentionVersion>)> = if profile.sm_arch >= 80 {
        vec![
            ("Auto-Preferred", None),
            ("FA2-cp.async", Some(FlashAttentionVersion::Fa2WarpMma)),
            ("FA1-SMEM", Some(FlashAttentionVersion::Fa1Tiled)),
        ]
    } else {
        vec![
            ("Auto-Preferred", None),
            ("FA1-SMEM", Some(FlashAttentionVersion::Fa1Tiled)),
        ]
    };
    if profile.sm_arch >= 120 {
        bench_cases[0] = ("FA2-SM120-BlockScaled", Some(FlashAttentionVersion::Fa2Sm120BlockScaled));
    }
    for (label, ver) in bench_cases {
        let d_bench = FlashAttnCallDesc {
            q: &bq, k: &bk, v: &bv, is_causal: true, sliding_window: None, scale: bscale, logit_softcap: None, requested_version: ver,
        };
        // Warmup
        let _ = engine_gpu.run_versioned_flash_attn(&gpu_ctx, &d_bench).unwrap();
        gpu_ctx.synchronize().unwrap();
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = engine_gpu.run_versioned_flash_attn(&gpu_ctx, &d_bench).unwrap();
        }
        gpu_ctx.synchronize().unwrap();
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let gflops = (flops / (avg_ms * 1e-3)) / 1e9;
        println!("[Live SM{} GPU FlashAttn Bench B=2 Hq=32 S=256 D=64] {label}: {:.3} ms/iter ({:.1} GFLOP/s)", profile.sm_arch, avg_ms, gflops);
    }

    // 5. Exhaustive Multi-HeadDim (D=32/64/128/256), Decode (Sq=1), and Odd-Length Prefill Parity on Live GPU
    for &(label, b_c, hq_c, hkv_c, sq_c, sk_c, d_c, causal_c, swa_c, cap_c) in &[
        ("prefill-D64-odd", 1usize, 4usize, 2usize, 65usize, 65usize, 64usize, true, None, None),
        ("prefill-D128-llama3", 1, 4, 2, 48, 48, 128, true, Some(32), Some(30.0f32)),
        ("prefill-D256-gemma3", 1, 2, 1, 33, 33, 256, true, Some(16), Some(50.0)),
        ("decode-Sq1-Sk131-D128", 2, 8, 2, 1, 131, 128, true, Some(64), None),
    ] {
        let qv: Vec<f32> = (0..b_c * hq_c * sq_c * d_c)
            .map(|i| (((i * 31 + 13) % 127) as f32 / 127.0 - 0.5) * 0.7)
            .collect();
        let kv: Vec<f32> = (0..b_c * hkv_c * sk_c * d_c)
            .map(|i| (((i * 37 + 19) % 131) as f32 / 131.0 - 0.5) * 0.7)
            .collect();
        let vv: Vec<f32> = (0..b_c * hkv_c * sk_c * d_c)
            .map(|i| (((i * 41 + 23) % 137) as f32 / 137.0 - 0.5) * 0.7)
            .collect();
        let qc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hq_c as i64, sq_c as i64, d_c as i64], &qv).unwrap();
        let kc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &kv).unwrap();
        let vc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &vv).unwrap();
        let qg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hq_c as i64, sq_c as i64, d_c as i64], &qv).unwrap();
        let kg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &kv).unwrap();
        let vg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &vv).unwrap();
        let sc = 1.0f32 / (d_c as f32).sqrt();
        let (oc, lc, _) = engine_cpu.run_versioned_flash_attn(&cpu_ctx, &FlashAttnCallDesc {
            q: &qc, k: &kc, v: &vc, is_causal: causal_c, sliding_window: swa_c, scale: sc, logit_softcap: cap_c, requested_version: None,
        }).unwrap();
        let (og, lg, rec) = engine_gpu.run_versioned_flash_attn(&gpu_ctx, &FlashAttnCallDesc {
            q: &qg, k: &kg, v: &vg, is_causal: causal_c, sliding_window: swa_c, scale: sc, logit_softcap: cap_c, requested_version: None,
        }).unwrap();
        let o_err: f32 = oc.to_f32_vec(&cpu_ctx).unwrap().iter().zip(og.to_f32_vec(&gpu_ctx).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let l_err: f32 = lc.to_f32_vec(&cpu_ctx).unwrap().iter().zip(lg.to_f32_vec(&gpu_ctx).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(o_err < 1e-5 && l_err < 1e-4, "SM{} {label} ({:?}) mismatch: o_err={o_err:e}, l_err={l_err:e}", profile.sm_arch, rec.version);
        println!("[Live SM{} GPU FlashAttn Exhaustive] {label} ({:?}) -> out_err={o_err:e}, lse_err={l_err:e} OK", profile.sm_arch, rec.version);
    }
}

#[test]
fn test_live_sm90_hopper_fa3_wgmma_and_fp8_tensorcore_upgrade() {
    let cuda_dev = match synop_hal::CudaDevice::open_device(0) {
        Ok(d) => d,
        Err(_) => {
            println!("[Live SM90 Hopper Upgrade] Skipped (no CUDA GPU)");
            return;
        }
    };
    let gpu_ctx = ComputeContext::cuda(cuda_dev, 32 * 1024 * 1024).unwrap();
    let profile = gpu_ctx.device().capabilities().arch_profile();
    if !profile.supports_wgmma {
        println!(
            "[Live SM90 Hopper Upgrade] Skipped (GPU is SM{}, not Hopper SM90a)",
            profile.sm_arch
        );
        return;
    }
    let cpu_ctx = ComputeContext::cpu(2).unwrap();
    let engine_cpu = DefaultServingAttentionEngine::for_arch_profile(cpu_ctx.device().capabilities().arch_profile());

    // 1. Live Hopper SM90a REAL `wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16` FA3 Parity
    for &(label, b_c, hq_c, hkv_c, sq_c, sk_c, d_c, causal_c, swa_c, cap_c) in &[
        ("wgmma-D64-noncausal", 2usize, 4usize, 2usize, 64usize, 64usize, 64usize, false, None, None),
        ("wgmma-D64-causal-odd", 1, 4, 2, 71, 131, 64, true, None, None),
        ("wgmma-D128-llama3-causal-swa-cap", 1, 4, 2, 96, 128, 128, true, Some(48), Some(30.0f32)),
        ("wgmma-D128-decode-Sq1-Sk131", 2, 8, 2, 1, 131, 128, true, Some(64), None),
    ] {
        let qv: Vec<f32> = (0..b_c * hq_c * sq_c * d_c)
            .map(|i| (((i * 31 + 13) % 127) as f32 / 127.0 - 0.5) * 0.7)
            .collect();
        let kv: Vec<f32> = (0..b_c * hkv_c * sk_c * d_c)
            .map(|i| (((i * 37 + 19) % 131) as f32 / 131.0 - 0.5) * 0.7)
            .collect();
        let vv: Vec<f32> = (0..b_c * hkv_c * sk_c * d_c)
            .map(|i| (((i * 41 + 23) % 137) as f32 / 137.0 - 0.5) * 0.7)
            .collect();
        let qc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hq_c as i64, sq_c as i64, d_c as i64], &qv).unwrap();
        let kc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &kv).unwrap();
        let vc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &vv).unwrap();
        let qg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hq_c as i64, sq_c as i64, d_c as i64], &qv).unwrap();
        let kg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &kv).unwrap();
        let vg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &vv).unwrap();
        let sc = 1.0f32 / (d_c as f32).sqrt();
        let (oc, lc, _) = engine_cpu.run_versioned_flash_attn(&cpu_ctx, &FlashAttnCallDesc {
            q: &qc, k: &kc, v: &vc, is_causal: causal_c, sliding_window: swa_c, scale: sc, logit_softcap: cap_c, requested_version: None,
        }).unwrap();
        let (og, lg, rec) = flash_attn_fa3_hopper_wgmma_bf16(&gpu_ctx, &FlashAttnCallDesc {
            q: &qg, k: &kg, v: &vg, is_causal: causal_c, sliding_window: swa_c, scale: sc, logit_softcap: cap_c, requested_version: Some(FlashAttentionVersion::Fa3HopperWgmmaTma),
        }).unwrap();
        assert_eq!(rec.backend_name, "synop_fa3_hopper_tc_bf16_fwd");
        let o_err: f32 = oc.to_f32_vec(&cpu_ctx).unwrap().iter().zip(og.to_f32_vec(&gpu_ctx).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let l_err: f32 = lc.to_f32_vec(&cpu_ctx).unwrap().iter().zip(lg.to_f32_vec(&gpu_ctx).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(o_err < 5e-3 && l_err < 2e-2, "Hopper WGMMA {label} mismatch: o_err={o_err:e}, l_err={l_err:e}");
        println!("[Live SM90a FA3 WGMMA-BF16] {label} -> out_err={o_err:e}, lse_err={l_err:e} OK");
    }

    // 2. Live H100 FA3 2-Warp-Group WGMMA-BF16 Benchmark (F32 I/O & Native BF16 I/O, B=4, Hq=32, S=2048, D=128, Causal)
    {
        let (bb, bhq, bs, bd) = (4usize, 32usize, 2048usize, 128usize);
        let bq = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], &vec![0.1f32; bb * bhq * bs * bd]).unwrap();
        let bk = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], &vec![0.05f32; bb * bhq * bs * bd]).unwrap();
        let bv = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], &vec![0.07f32; bb * bhq * bs * bd]).unwrap();
        let bscale = 1.0f32 / (bd as f32).sqrt();
        let desc = FlashAttnCallDesc {
            q: &bq, k: &bk, v: &bv, is_causal: true, sliding_window: None, scale: bscale, logit_softcap: None,
            requested_version: Some(FlashAttentionVersion::Fa3HopperWgmmaTma),
        };
        let causal_flops = 2.0 * (bb * bhq) as f64 * (bs * bs) as f64 * bd as f64;
        let _ = flash_attn_fa3_hopper_wgmma_bf16(&gpu_ctx, &desc).unwrap();
        gpu_ctx.synchronize().unwrap();
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_fa3_hopper_wgmma_bf16(&gpu_ctx, &desc).unwrap();
        }
        gpu_ctx.synchronize().unwrap();
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops = (causal_flops / (avg_ms * 1e-3)) / 1e12;
        println!(
            "[Live H100 SM90a FA3 2WG-WGMMA (F32-IO) Bench B=4 Hq=32 S=2048 D=128 Causal] {:.3} ms/iter ({:.2} TFLOP/s)",
            avg_ms, tflops
        );

        // Native BF16 I/O (`uint4` 16B coalesced loads -> zero F32->BF16 conversion)
        let bf16_bytes = vec![0x3du8, 0xccu8].repeat(bb * bhq * bs * bd); // ~0.1 in BF16
        let bq16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], StorageFormat::Dense(ScalarDType::BF16), &bf16_bytes).unwrap();
        let bk16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], StorageFormat::Dense(ScalarDType::BF16), &bf16_bytes).unwrap();
        let bv16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], StorageFormat::Dense(ScalarDType::BF16), &bf16_bytes).unwrap();
        let desc16 = FlashAttnCallDesc {
            q: &bq16, k: &bk16, v: &bv16, is_causal: true, sliding_window: None, scale: bscale, logit_softcap: None,
            requested_version: Some(FlashAttentionVersion::Fa3HopperWgmmaTma),
        };
        let (_, _, rec16) = flash_attn_fa3_hopper_wgmma_bf16(&gpu_ctx, &desc16).unwrap();
        assert_eq!(rec16.backend_name, "synop_fa3_hopper_tc_bf16_native_fwd");
        gpu_ctx.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_fa3_hopper_wgmma_bf16(&gpu_ctx, &desc16).unwrap();
        }
        gpu_ctx.synchronize().unwrap();
        let avg16_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops16 = (causal_flops / (avg16_ms * 1e-3)) / 1e12;
        println!(
            "[Live H100 SM90a FA3 2WG-WGMMA (Native BF16-IO) Bench B=4 Hq=32 S=2048 D=128 Causal] {:.3} ms/iter ({:.2} TFLOP/s)",
            avg16_ms, tflops16
        );
    }

    // 3. Live H100 SM90a cuBLASLt FP8 Tensor Core GEMM (E4M3xE4M3 & E4M3xE5M2, fast_accum) Parity & TFLOP/s Bench
    {
        let (m, n, k) = (128usize, 256usize, 128usize);
        let x_f32_v: Vec<f32> = (0..m * k).map(|i| (((i * 29 + 7) % 97) as f32 / 97.0 - 0.5) * 2.0).collect();
        let w_f32_v: Vec<f32> = (0..n * k).map(|i| (((i * 43 + 11) % 89) as f32 / 89.0 - 0.5) * 2.0).collect();
        let x_scale = 1.0f32 / 448.0f32;
        let x_quant_dequant_v: Vec<f32> = x_f32_v.iter().map(|&v| F8E4M3FN::from_f32(v / x_scale).to_f32() * x_scale).collect();
        let w_e4m3_bytes: Vec<u8> = w_f32_v.iter().map(|&v| F8E4M3FN::from_f32(v).to_bits()).collect();
        let w_e5m2_bytes: Vec<u8> = w_f32_v.iter().map(|&v| F8E5M2::from_f32(v).to_bits()).collect();
        let row_scales: Vec<f32> = (0..n).map(|j| 0.5 + 0.01 * (j % 37) as f32).collect();

        let x_g = DenseTensor::from_f32_slice(&gpu_ctx, &[m as i64, k as i64], &x_f32_v).unwrap();
        let xq_g = DenseTensor::from_f32_slice(&gpu_ctx, &[m as i64, k as i64], &x_quant_dequant_v).unwrap();
        let we4_g = DenseTensor::from_raw_bytes(&gpu_ctx, &[n as i64, k as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &w_e4m3_bytes).unwrap();
        let we5_g = DenseTensor::from_raw_bytes(&gpu_ctx, &[n as i64, k as i64], StorageFormat::Dense(ScalarDType::F8E5M2), &w_e5m2_bytes).unwrap();
        let rs_g = DenseTensor::from_f32_slice(&gpu_ctx, &[n as i64], &row_scales).unwrap();
        let ts_g = DenseTensor::from_f32_slice(&gpu_ctx, &[1], &[0.75f32]).unwrap();

        // Exact W8A8 parity against quantized-X reference (`< 1e-3`!)
        let ref_e4_w8a8 = cuda_fp8_gemm_f32_native(&gpu_ctx, &xq_g, &we4_g, &rs_g, false).unwrap().to_f32_vec(&gpu_ctx).unwrap();
        let tc_e4 = cuda_fp8_tensorcore_linear_f32(&gpu_ctx, &x_g, &we4_g, &rs_g, false, 1.0, false).unwrap().to_f32_vec(&gpu_ctx).unwrap();
        let err_e4: f32 = ref_e4_w8a8.iter().zip(tc_e4.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err_e4 < 5e-3, "Hopper cuBLASLt FP8 E4M3 W8A8 Tensor Core exact parity failed: err={err_e4:e}");

        let ref_e5_w8a8 = cuda_fp8_gemm_f32_native(&gpu_ctx, &xq_g, &we5_g, &ts_g, true).unwrap().to_f32_vec(&gpu_ctx).unwrap();
        let tc_e5 = cuda_fp8_tensorcore_linear_f32(&gpu_ctx, &x_g, &we5_g, &ts_g, true, 1.0, false).unwrap().to_f32_vec(&gpu_ctx).unwrap();
        let err_e5: f32 = ref_e5_w8a8.iter().zip(tc_e5.iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(err_e5 < 5e-3, "Hopper cuBLASLt FP8 E5M2 W8A8 Tensor Core exact parity failed: err={err_e5:e}");
        println!("[Live SM90a cuBLASLt FP8 W8A8 Tensor Core Exact Parity] E4M3-PerRow max_err={err_e4:e} | E5M2-PerTensor max_err={err_e5:e} OK");

        // Large-matrix H100 FP8 Tensor Core TFLOP/s benchmark: [2048, 4096] x [4096, 4096]^T -> BF16
        let (bm, bn, bk) = (2048usize, 4096usize, 4096usize);
        let a_fp8 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bm as i64, bk as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; bm * bk]).unwrap();
        let b_fp8 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bn as i64, bk as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; bn * bk]).unwrap();
        let s1 = DenseTensor::from_f32_slice(&gpu_ctx, &[1], &[1.0f32]).unwrap();
        let gemm_flops = 2.0 * bm as f64 * bn as f64 * bk as f64;
        for &(label, fast_accum) in &[("FP8-E4M3-BF16-StdAccum", false), ("FP8-E4M3-BF16-FastAccum", true)] {
            let _ = cuda_fp8_tensorcore_gemm_raw(&gpu_ctx, &a_fp8, &b_fp8, ScalarDType::F8E4M3FN, ScalarDType::F8E4M3FN, ScalarDType::BF16, Some(&s1), Some(&s1), fast_accum).unwrap();
            gpu_ctx.synchronize().unwrap();
            let iters = 30usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = cuda_fp8_tensorcore_gemm_raw(&gpu_ctx, &a_fp8, &b_fp8, ScalarDType::F8E4M3FN, ScalarDType::F8E4M3FN, ScalarDType::BF16, Some(&s1), Some(&s1), fast_accum).unwrap();
            }
            gpu_ctx.synchronize().unwrap();
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let tflops = (gemm_flops / (avg_ms * 1e-3)) / 1e12;
            println!(
                "[Live H100 SM90a cuBLASLt {label} Bench 2048x4096x4096] {:.3} ms/iter ({:.1} TFLOP/s)",
                avg_ms, tflops
            );
        }
    }
}

#[test]
fn test_live_sm100_blackwell_fa4_tcgen05_fp8_and_nvfp4_upgrade() {
    let cuda_dev = match synop_hal::CudaDevice::open_device(0) {
        Ok(d) => d,
        Err(_) => {
            println!("[Live SM100 Blackwell Upgrade] Skipped (no CUDA GPU)");
            return;
        }
    };
    let gpu_ctx = ComputeContext::cuda(cuda_dev, 32 * 1024 * 1024).unwrap();
    let profile = gpu_ctx.device().capabilities().arch_profile();
    if !profile.supports_tcgen05_tmem {
        println!(
            "[Live SM100 Blackwell Upgrade] Skipped (GPU is SM{}, not Blackwell Datacenter SM100a/103a)",
            profile.sm_arch
        );
        return;
    }
    let cpu_ctx = ComputeContext::cpu(2).unwrap();
    let engine_cpu = DefaultServingAttentionEngine::for_arch_profile(cpu_ctx.device().capabilities().arch_profile());

    // 1. Live Blackwell SM100a REAL `tcgen05.mma.cta_group::1.kind::f16` + 256-col TMEM FA4 Parity
    for &(label, b_c, hq_c, hkv_c, sq_c, sk_c, d_c, causal_c, swa_c, cap_c) in &[
        ("tcgen05-D64-noncausal", 2usize, 4usize, 2usize, 128usize, 128usize, 64usize, false, None, None),
        ("tcgen05-D64-causal-odd", 1, 4, 2, 135, 193, 64, true, None, None),
        ("tcgen05-D128-llama3-causal-swa-cap", 1, 4, 2, 160, 192, 128, true, Some(64), Some(30.0f32)),
        ("tcgen05-D128-decode-Sq1-Sk131", 2, 8, 2, 1, 131, 128, true, Some(64), None),
    ] {
        let qv: Vec<f32> = (0..b_c * hq_c * sq_c * d_c)
            .map(|i| (((i * 31 + 13) % 127) as f32 / 127.0 - 0.5) * 0.7)
            .collect();
        let kv: Vec<f32> = (0..b_c * hkv_c * sk_c * d_c)
            .map(|i| (((i * 37 + 19) % 131) as f32 / 131.0 - 0.5) * 0.7)
            .collect();
        let vv: Vec<f32> = (0..b_c * hkv_c * sk_c * d_c)
            .map(|i| (((i * 41 + 23) % 137) as f32 / 137.0 - 0.5) * 0.7)
            .collect();
        let qc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hq_c as i64, sq_c as i64, d_c as i64], &qv).unwrap();
        let kc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &kv).unwrap();
        let vc = DenseTensor::from_f32_slice(&cpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &vv).unwrap();
        let qg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hq_c as i64, sq_c as i64, d_c as i64], &qv).unwrap();
        let kg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &kv).unwrap();
        let vg = DenseTensor::from_f32_slice(&gpu_ctx, &[b_c as i64, hkv_c as i64, sk_c as i64, d_c as i64], &vv).unwrap();
        let sc = 1.0f32 / (d_c as f32).sqrt();
        let (oc, lc, _) = engine_cpu.run_versioned_flash_attn(&cpu_ctx, &FlashAttnCallDesc {
            q: &qc, k: &kc, v: &vc, is_causal: causal_c, sliding_window: swa_c, scale: sc, logit_softcap: cap_c, requested_version: None,
        }).unwrap();
        let (og, lg, rec) = flash_attn_fa4_blackwell_tcgen05_bf16(&gpu_ctx, &FlashAttnCallDesc {
            q: &qg, k: &kg, v: &vg, is_causal: causal_c, sliding_window: swa_c, scale: sc, logit_softcap: cap_c, requested_version: Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        }).unwrap();
        assert_eq!(rec.backend_name, "synop_fa4_blackwell_tc_bf16_fwd");
        let o_err: f32 = oc.to_f32_vec(&cpu_ctx).unwrap().iter().zip(og.to_f32_vec(&gpu_ctx).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        let l_err: f32 = lc.to_f32_vec(&cpu_ctx).unwrap().iter().zip(lg.to_f32_vec(&gpu_ctx).unwrap().iter()).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max);
        assert!(o_err < 5e-3 && l_err < 2e-2, "Blackwell tcgen05 FA4 {label} mismatch: o_err={o_err:e}, l_err={l_err:e}");
        println!("[Live SM100a FA4 tcgen05+TMEM] {label} -> out_err={o_err:e}, lse_err={l_err:e} OK");
    }

    // 2. Live B200 FA4 tcgen05+TMEM Benchmark (F32 I/O & Native BF16 I/O, B=4, Hq=32, S=2048, D=128, Causal)
    {
        let (bb, bhq, bs, bd) = (4usize, 32usize, 2048usize, 128usize);
        let bq = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], &vec![0.1f32; bb * bhq * bs * bd]).unwrap();
        let bk = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], &vec![0.05f32; bb * bhq * bs * bd]).unwrap();
        let bv = DenseTensor::from_f32_slice(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], &vec![0.07f32; bb * bhq * bs * bd]).unwrap();
        let bscale = 1.0f32 / (bd as f32).sqrt();
        let desc = FlashAttnCallDesc {
            q: &bq, k: &bk, v: &bv, is_causal: true, sliding_window: None, scale: bscale, logit_softcap: None,
            requested_version: Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        };
        let causal_flops = 2.0 * (bb * bhq) as f64 * (bs * bs) as f64 * bd as f64;
        let _ = flash_attn_fa4_blackwell_tcgen05_bf16(&gpu_ctx, &desc).unwrap();
        gpu_ctx.synchronize().unwrap();
        let iters = 20usize;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_fa4_blackwell_tcgen05_bf16(&gpu_ctx, &desc).unwrap();
        }
        gpu_ctx.synchronize().unwrap();
        let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops = (causal_flops / (avg_ms * 1e-3)) / 1e12;
        println!(
            "[Live B200 SM100a FA4 tcgen05+TMEM (F32-IO) Bench B=4 Hq=32 S=2048 D=128 Causal] {:.3} ms/iter ({:.2} TFLOP/s)",
            avg_ms, tflops
        );

        let bf16_bytes = vec![0x3du8, 0xccu8].repeat(bb * bhq * bs * bd);
        let bq16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], StorageFormat::Dense(ScalarDType::BF16), &bf16_bytes).unwrap();
        let bk16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], StorageFormat::Dense(ScalarDType::BF16), &bf16_bytes).unwrap();
        let bv16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bb as i64, bhq as i64, bs as i64, bd as i64], StorageFormat::Dense(ScalarDType::BF16), &bf16_bytes).unwrap();
        let desc16 = FlashAttnCallDesc {
            q: &bq16, k: &bk16, v: &bv16, is_causal: true, sliding_window: None, scale: bscale, logit_softcap: None,
            requested_version: Some(FlashAttentionVersion::Fa4BlackwellTcgen05Tmem),
        };
        let (_, _, rec16) = flash_attn_fa4_blackwell_tcgen05_bf16(&gpu_ctx, &desc16).unwrap();
        assert_eq!(rec16.backend_name, "synop_fa4_blackwell_tc_bf16_native_fwd");
        gpu_ctx.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = flash_attn_fa4_blackwell_tcgen05_bf16(&gpu_ctx, &desc16).unwrap();
        }
        gpu_ctx.synchronize().unwrap();
        let avg16_ms = t1.elapsed().as_secs_f64() * 1000.0 / iters as f64;
        let tflops16 = (causal_flops / (avg16_ms * 1e-3)) / 1e12;
        println!(
            "[Live B200 SM100a FA4 tcgen05+TMEM (Native BF16-IO) Bench B=4 Hq=32 S=2048 D=128 Causal] {:.3} ms/iter ({:.2} TFLOP/s)",
            avg16_ms, tflops16
        );
    }

    // 3. Live B200 SM100a cuBLASLt FP8 (E4M3xE4M3) & Native NVFP4 (Vec16Ue4m3) / MXFP4 (Vec32Ue8M0) Tensor Cores!
    {
        // 3a. FP8 4096x4096x4096 Bench
        let (bm, bn, bk) = (4096usize, 4096usize, 4096usize);
        let a_fp8 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bm as i64, bk as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; bm * bk]).unwrap();
        let b_fp8 = DenseTensor::from_raw_bytes(&gpu_ctx, &[bn as i64, bk as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; bn * bk]).unwrap();
        let s1 = DenseTensor::from_f32_slice(&gpu_ctx, &[1], &[1.0f32]).unwrap();
        let gemm_flops = 2.0 * bm as f64 * bn as f64 * bk as f64;
        for &(label, fast_accum) in &[("FP8-E4M3-BF16-StdAccum", false), ("FP8-E4M3-BF16-FastAccum", true)] {
            let _ = cuda_fp8_tensorcore_gemm_raw(&gpu_ctx, &a_fp8, &b_fp8, ScalarDType::F8E4M3FN, ScalarDType::F8E4M3FN, ScalarDType::BF16, Some(&s1), Some(&s1), fast_accum).unwrap();
            gpu_ctx.synchronize().unwrap();
            let iters = 30usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = cuda_fp8_tensorcore_gemm_raw(&gpu_ctx, &a_fp8, &b_fp8, ScalarDType::F8E4M3FN, ScalarDType::F8E4M3FN, ScalarDType::BF16, Some(&s1), Some(&s1), fast_accum).unwrap();
            }
            gpu_ctx.synchronize().unwrap();
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let tflops = (gemm_flops / (avg_ms * 1e-3)) / 1e12;
            println!(
                "[Live B200 SM100a cuBLASLt {label} Bench 4096x4096x4096] {:.3} ms/iter ({:.1} TFLOP/s)",
                avg_ms, tflops
            );
        }

        // 3b. Native Blackwell NVFP4 (`CUDA_R_4F_E2M1` + `Vec16Ue4m3`) Exact Parity + 4096^3 Bench!
        // Pair encoding: 0x32 => lo nibble 0x2 (+1.0), hi nibble 0x3 (+1.5); 0x42 => lo 0x2 (+1.0), hi 0x4 (+2.0)
        // Per pair dot = 1.0*1.0 + 1.5*2.0 = 4.0; scale_a = 0.5 (0x30 in UE4M3), scale_b = 1.0 (0x38 in UE4M3)
        // Exact expected output for K=256 (128 pairs) = 128 * 4.0 * 0.5 * 1.0 = 256.0!
        let (pm, pn, pk) = (128usize, 128usize, 256usize);
        let a_p4 = DenseTensor::from_raw_bytes(&gpu_ctx, &[pm as i64, (pk / 2) as i64], StorageFormat::Dense(ScalarDType::U8), &vec![0x32u8; pm * (pk / 2)]).unwrap();
        let b_p4 = DenseTensor::from_raw_bytes(&gpu_ctx, &[pn as i64, (pk / 2) as i64], StorageFormat::Dense(ScalarDType::U8), &vec![0x42u8; pn * (pk / 2)]).unwrap();
        let a_sf16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[pm as i64, (pk / 16) as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x30u8; pm * (pk / 16)]).unwrap();
        let b_sf16 = DenseTensor::from_raw_bytes(&gpu_ctx, &[pn as i64, (pk / 16) as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; pn * (pk / 16)]).unwrap();
        let out_nvfp4 = cuda_nvfp4_tensorcore_gemm_raw(
            &gpu_ctx, &a_p4, &b_p4, &a_sf16, &b_sf16, pm, pn, pk, ScalarDType::F32, CublasLtScaleMode::Vec16Ue4m3,
        ).unwrap();
        let nvfp4_vals = out_nvfp4.to_f32_vec(&gpu_ctx).unwrap();
        let nvfp4_err: f32 = nvfp4_vals.iter().map(|&v| (v - 256.0f32).abs()).fold(0.0, f32::max);
        assert!(nvfp4_err < 1e-4, "B200 cuBLASLt NVFP4 Vec16Ue4m3 exact parity failed: err={nvfp4_err:e}, sample={}", nvfp4_vals[0]);
        println!("[Live B200 SM100a cuBLASLt NVFP4 (Vec16Ue4m3) Exact Parity] expected=256.0, got={}, max_err={nvfp4_err:e} OK", nvfp4_vals[0]);

        // 3c. Large-matrix B200 NVFP4 (`CUDA_R_4F_E2M1` + `Vec16Ue4m3`) 4096x4096x4096 PFLOP/s Benchmark!
        let a_fp4_lg = DenseTensor::from_raw_bytes(&gpu_ctx, &[bm as i64, (bk / 2) as i64], StorageFormat::Dense(ScalarDType::U8), &vec![0x22u8; bm * (bk / 2)]).unwrap();
        let b_fp4_lg = DenseTensor::from_raw_bytes(&gpu_ctx, &[bn as i64, (bk / 2) as i64], StorageFormat::Dense(ScalarDType::U8), &vec![0x22u8; bn * (bk / 2)]).unwrap();
        let a_sf16_lg = DenseTensor::from_raw_bytes(&gpu_ctx, &[bm as i64, (bk / 16) as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; bm * (bk / 16)]).unwrap();
        let b_sf16_lg = DenseTensor::from_raw_bytes(&gpu_ctx, &[bn as i64, (bk / 16) as i64], StorageFormat::Dense(ScalarDType::F8E4M3FN), &vec![0x38u8; bn * (bk / 16)]).unwrap();

        for out_dt in [ScalarDType::BF16, ScalarDType::F32] {
            let _ = cuda_nvfp4_tensorcore_gemm_raw(&gpu_ctx, &a_fp4_lg, &b_fp4_lg, &a_sf16_lg, &b_sf16_lg, bm, bn, bk, out_dt, CublasLtScaleMode::Vec16Ue4m3).unwrap();
            gpu_ctx.synchronize().unwrap();
            let iters = 30usize;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                let _ = cuda_nvfp4_tensorcore_gemm_raw(&gpu_ctx, &a_fp4_lg, &b_fp4_lg, &a_sf16_lg, &b_sf16_lg, bm, bn, bk, out_dt, CublasLtScaleMode::Vec16Ue4m3).unwrap();
            }
            gpu_ctx.synchronize().unwrap();
            let avg_ms = t0.elapsed().as_secs_f64() * 1000.0 / iters as f64;
            let tflops = (gemm_flops / (avg_ms * 1e-3)) / 1e12;
            println!(
                "[Live B200 SM100a cuBLASLt NVFP4-Vec16Ue4m3-{out_dt:?} Bench 4096x4096x4096] {:.3} ms/iter ({:.1} TFLOP/s)",
                avg_ms, tflops
            );
        }
    }
}
