//! Multi-Generation GPU Architecture (SM70..SM121) & FlashAttention Version/Porting E2E Suite:
//! 1. Verifies exact hardware capability separation across SM70, SM75, SM80, SM86, SM89, SM90,
//!    SM100, SM103, SM120, and SM121 — crucially blocking Hopper `wgmma` (FA3) on SM100/SM120
//!    and blocking Blackwell DC `tcgen05`/TMEM (FA4) on Blackwell Workstation SM120/SM121!
//! 2. Verifies `NvrtcTargetResolver` arch-specific `compute_90a`/`compute_100a`/`compute_103a`/
//!    `compute_120a`/`compute_121a` selection and safe toolkit-version clamping (CUDA 12.4 vs 12.8/12.9).
//! 3. Verifies real `NvrtcCompiler::probe_and_load()` (pure CPU PTX compile, zero GPU contention!)
//!    compiling `FLASH_ATTN_TILED_CUDA_SRC` across SM75, SM80, SM89, SM90, SM100(clamped), SM120(clamped).
//! 4. Verifies `ExternalFlashAttnPort` + `FlashAttnBackendRegistry` plugin dispatch & native fallback.

use std::sync::Arc;

use synop_compute::{
    resolve_flash_attention_version, sdpa, ComputeContext, ComputeResult, DenseTensor,
    ExternalFlashAttnPort, FlashAttnBackendRegistry, FlashAttnCallDesc, FlashAttnTileConfig,
    KvCacheStorageMode, FLASH_ATTN_TILED_CUDA_SRC,
};
use synop_hal::{
    FlashAttentionVersion, GpuArchFamily, GpuArchProfile, NvrtcCompiler, NvrtcTargetResolver,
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
    let r129_103 = NvrtcTargetResolver::resolve_for_nvrtc(103, 12, 9);
    assert_eq!((r129_103.arch_flag, r129_103.clamped_by_toolkit), ("--gpu-architecture=compute_103a", false));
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
fn test_real_nvrtc_multi_arch_ptx_compile_and_external_flash_attn_port_spi() {
    // 1. Real `libnvrtc.so` compilation via `synop-hal::NvrtcCompiler` (pure CPU, 0 VRAM, 0 GPU launch!)
    if let Some(nvrtc) = NvrtcCompiler::probe_and_load() {
        let (maj, min) = nvrtc.toolkit_version();
        for sm in [75u32, 80, 89, 90, 100, 120] {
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
        }
        println!("[Real NVRTC {maj}.{min} Multi-Arch PTX] Compiled ALL 5 FlashAttention Generation Kernels for SM75/80/89/90a/100/120 OK");
    }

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
    assert_eq!(out_native.to_f32_vec(&ctx).unwrap(), out_port.to_f32_vec(&ctx).unwrap());

    // Unregister -> clean restoration to native backend!
    FlashAttnBackendRegistry::global().unregister("custom_ported_flash_attn_plugin");
    let (_, _, r_after) = engine.run_versioned_flash_attn(&ctx, &desc).unwrap();
    assert!(!r_after.used_external_port);
    println!("[ExternalFlashAttnPort SPI] Priority Plugin Dispatch + Clean Unregister Native Fallback OK");
}
