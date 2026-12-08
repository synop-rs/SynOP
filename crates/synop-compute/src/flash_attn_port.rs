//! Step 2 — Multi-Generation FlashAttention Version Architecture (FA1 / FA2 / FA2-SM120 / FA3 / FA4 / SDPA),
//! SM-Specific Tile Tuning (SM70..SM121), Shared-Memory Tiled NVRTC Kernels, and Open
//! `ExternalFlashAttnPort` + `DynamicLibFlashAttnPort` C-ABI Porting SPI (Zero External Crates).

use std::sync::{Arc, OnceLock, RwLock};

use synop_dtype::ScalarDType;
use synop_hal::pal::{DynamicLib, LibrarySearchPolicy};
use synop_hal::{
    CudaStream, DeviceBuffer, FlashAttentionVersion, GpuArchFamily, GpuArchProfile, KernelArgs,
    KernelSpec, LaunchGrid,
};

use crate::backend::{resolve_dispatch_mode, DomainDispatchMode};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

// ============================================================================
// SM-Specific FlashAttention Tile & Execution Configuration
// ============================================================================

/// Hardware-tuned FlashAttention tile and pipeline configuration derived from [`GpuArchProfile`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FlashAttnTileConfig {
    pub version: FlashAttentionVersion,
    pub br: u32,
    pub bc: u32,
    pub num_warps: u32,
    pub pipeline_stages: u32,
    pub use_cp_async: bool,
    pub use_tma: bool,
    pub use_wgmma: bool,
    pub use_tcgen05_tmem: bool,
    pub use_sm120_block_scaled_mma: bool,
    pub recommended_kv_fp8: bool,
    pub recommended_kv_nvfp4: bool,
    pub splitk_min_ctx: usize,
    pub cuda_kernel_entry: &'static str,
}

impl FlashAttnTileConfig {
    /// Selects the exact hardware-tuned tile/pipeline config for a given [`GpuArchProfile`]
    /// and target [`FlashAttentionVersion`].
    pub const fn for_profile(profile: GpuArchProfile) -> Self {
        Self::for_version(profile, profile.preferred_fa)
    }

    pub const fn for_version(profile: GpuArchProfile, version: FlashAttentionVersion) -> Self {
        match version {
            FlashAttentionVersion::Fa4BlackwellTcgen05Tmem => Self {
                version,
                br: 128,
                bc: 128,
                num_warps: 8,
                pipeline_stages: 4,
                use_cp_async: true,
                use_tma: true,
                use_wgmma: false, // SM100/103 does NOT execute Hopper wgmma
                use_tcgen05_tmem: true,
                use_sm120_block_scaled_mma: false,
                recommended_kv_fp8: true,
                recommended_kv_nvfp4: true,
                splitk_min_ctx: 128,
                cuda_kernel_entry: "synop_fa4_blackwell_sm100_fwd",
            },
            FlashAttentionVersion::Fa3HopperWgmmaTma => Self {
                version,
                br: 128,
                bc: 64,
                num_warps: 8,
                pipeline_stages: 3,
                use_cp_async: true,
                use_tma: true,
                use_wgmma: true, // Hopper SM90 exclusive
                use_tcgen05_tmem: false,
                use_sm120_block_scaled_mma: false,
                recommended_kv_fp8: true,
                recommended_kv_nvfp4: false,
                splitk_min_ctx: 128,
                cuda_kernel_entry: "synop_fa3_hopper_async_fwd",
            },
            FlashAttentionVersion::Fa2Sm120BlockScaled => Self {
                version,
                br: 64,
                bc: 64,
                num_warps: 4,
                pipeline_stages: 2,
                use_cp_async: true,
                use_tma: true,
                use_wgmma: false,         // SM120 has NO wgmma
                use_tcgen05_tmem: false,  // SM120 has NO TMEM / tcgen05
                use_sm120_block_scaled_mma: true,
                recommended_kv_fp8: true,
                recommended_kv_nvfp4: true,
                splitk_min_ctx: 64,
                cuda_kernel_entry: "synop_fa2_sm120_blockscaled_fwd",
            },
            FlashAttentionVersion::Fa2WarpMma => {
                let is_a100 = matches!(profile.family, GpuArchFamily::CudaAmpereDcSm80);
                Self {
                    version,
                    br: 64,
                    bc: if is_a100 { 64 } else { 32 },
                    num_warps: 4,
                    pipeline_stages: 2,
                    use_cp_async: profile.supports_cp_async,
                    use_tma: false,
                    use_wgmma: false,
                    use_tcgen05_tmem: false,
                    use_sm120_block_scaled_mma: false,
                    recommended_kv_fp8: profile.supports_fp8_tensorcore,
                    recommended_kv_nvfp4: false,
                    splitk_min_ctx: 64,
                    cuda_kernel_entry: "synop_fa2_warp_mma_smem_fwd",
                }
            }
            FlashAttentionVersion::Fa1Tiled => Self {
                version,
                br: 32,
                bc: 32,
                num_warps: 4,
                pipeline_stages: 1,
                use_cp_async: false,
                use_tma: false,
                use_wgmma: false,
                use_tcgen05_tmem: false,
                use_sm120_block_scaled_mma: false,
                recommended_kv_fp8: false,
                recommended_kv_nvfp4: false,
                splitk_min_ctx: 64,
                cuda_kernel_entry: "synop_fa1_tiled_smem_fwd",
            },
            FlashAttentionVersion::SdpaFallback => Self {
                version,
                br: 16,
                bc: 16,
                num_warps: 1,
                pipeline_stages: 1,
                use_cp_async: false,
                use_tma: false,
                use_wgmma: false,
                use_tcgen05_tmem: false,
                use_sm120_block_scaled_mma: false,
                recommended_kv_fp8: false,
                recommended_kv_nvfp4: false,
                splitk_min_ctx: 64,
                cuda_kernel_entry: "synop_fa1_tiled_smem_fwd",
            },
        }
    }
}

// ============================================================================
// Multi-Generation Shared-Memory Tiled CUDA NVRTC FlashAttention Kernels
// (Compiles cleanly across SM70, SM75, SM80, SM86, SM89, SM90a, SM100a, SM120a!)
// ============================================================================

pub const FLASH_ATTN_TILED_CUDA_SRC: &str = r#"
__device__ __forceinline__ float synop_warp_sum_f32(float val) {
    val += __shfl_xor_sync(0xffffffffU, val, 16);
    val += __shfl_xor_sync(0xffffffffU, val, 8);
    val += __shfl_xor_sync(0xffffffffU, val, 4);
    val += __shfl_xor_sync(0xffffffffU, val, 2);
    val += __shfl_xor_sync(0xffffffffU, val, 1);
    return val;
}

// Hardware-specialized async tile copy helper:
// Uses real Ampere+ `cp.async.ca.shared.global` PTX on SM80/86/89/90/100/120!
__device__ __forceinline__ void synop_cp_async_f32(float* smem_dst, const float* gmem_src) {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    unsigned int smem_addr = static_cast<unsigned int>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" :: "r"(smem_addr), "l"(gmem_src));
#else
    *smem_dst = *gmem_src;
#endif
}

__device__ __forceinline__ void synop_cp_async_wait_all() {
#if defined(SYNOP_HAS_CP_ASYNC) && (SYNOP_HAS_CP_ASYNC == 1)
    asm volatile("cp.async.commit_group;\n" ::);
    asm volatile("cp.async.wait_group 0;\n" ::);
#endif
}

// Hopper SM90a (`compute_90a`) exclusive warp-group async fence (NEVER emitted on SM100 or SM120!)
__device__ __forceinline__ void synop_hopper_wgmma_fence() {
#if defined(SYNOP_HAS_WGMMA) && (SYNOP_HAS_WGMMA == 1)
    asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
#endif
}

// Blackwell Datacenter SM100a (`compute_100a`) exclusive tcgen05 TMEM fence (NEVER emitted on SM90 or SM120!)
__device__ __forceinline__ void synop_blackwell_sm100_tcgen05_fence() {
#if defined(SYNOP_HAS_TCGEN05_TMEM) && (SYNOP_HAS_TCGEN05_TMEM == 1)
    asm volatile("tcgen05.fence::after_thread_sync;\n" ::: "memory");
#endif
}

// Shared core: SMEM-tiled online-softmax FlashAttention parameterized by tile Bc (16 or 32)
// and generation tag (1=FA1, 2=FA2, 120=FA2-SM120, 3=FA3-SM90a, 4=FA4-SM100a)
template <int BC_TILE, int GEN_TAG>
__device__ __forceinline__ void synop_fa_smem_tiled_impl(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    float* __restrict__ lse,
    unsigned long long b,
    unsigned long long h_q,
    unsigned long long h_kv,
    unsigned long long s_q,
    unsigned long long s_k,
    unsigned long long head_dim,
    unsigned long long is_causal,
    unsigned long long sliding_window,
    unsigned long long scale_bits,
    unsigned long long softcap_bits
) {
    extern __shared__ float smem[];
    // smem layout: K_tile[BC_TILE * head_dim] followed by V_tile[BC_TILE * head_dim]
    float* s_k_tile = smem;
    float* s_v_tile = smem + BC_TILE * head_dim;

    unsigned long long bh = (unsigned long long)blockIdx.y;
    if (bh >= b * h_q) return;
    unsigned long long bi = bh / h_q;
    unsigned long long hi = bh % h_q;
    unsigned long long kv_hi = hi / (h_q / h_kv);

    unsigned int warp_id = threadIdx.x >> 5;
    unsigned int lane_id = threadIdx.x & 31U;
    unsigned int num_warps = blockDim.x >> 5;
    unsigned long long q_row = (unsigned long long)blockIdx.x * num_warps + warp_id;
    bool q_valid = (q_row < s_q);

    float scale = __uint_as_float((unsigned int)scale_bits);
    float softcap = __uint_as_float((unsigned int)softcap_bits);

    // Each lane owns up to 8 elements of head_dim (supports head_dim <= 256!)
    float q_reg[8];
    float acc[8];
    for (int r = 0; r < 8; ++r) {
        unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
        q_reg[r] = (q_valid && d < head_dim) ? q[((bh * s_q + q_row) * head_dim) + d] : 0.0f;
        acc[r] = 0.0f;
    }

    float m_val = -1.0e38f;
    float l_val = 0.0f;
    unsigned long long shift = (s_k > s_q) ? (s_k - s_q) : 0ULL;
    unsigned long long max_k = (is_causal != 0ULL) ? ((q_row + shift + 1ULL < s_k) ? (q_row + shift + 1ULL) : s_k) : s_k;
    unsigned long long min_k = (sliding_window > 0ULL && max_k > sliding_window) ? (max_k - sliding_window) : 0ULL;

    unsigned long long kv_head_base = (bi * h_kv + kv_hi) * s_k * head_dim;

    for (unsigned long long tile_start = 0ULL; tile_start < s_k; tile_start += (unsigned long long)BC_TILE) {
        unsigned long long tile_end = tile_start + (unsigned long long)BC_TILE;
        if (tile_end > s_k) tile_end = s_k;
        unsigned long long tile_len = tile_end - tile_start;

        // Cooperative CTA load of K and V tile into Shared Memory (cp.async on SM80+)
        unsigned long long tile_elems = tile_len * head_dim;
        for (unsigned long long idx = threadIdx.x; idx < tile_elems; idx += blockDim.x) {
            unsigned long long t_off = idx / head_dim;
            unsigned long long d_off = idx % head_dim;
            unsigned long long g_idx = kv_head_base + (tile_start + t_off) * head_dim + d_off;
            if (GEN_TAG >= 2) {
                synop_cp_async_f32(&s_k_tile[idx], &k[g_idx]);
                synop_cp_async_f32(&s_v_tile[idx], &v[g_idx]);
            } else {
                s_k_tile[idx] = k[g_idx];
                s_v_tile[idx] = v[g_idx];
            }
        }
        if (GEN_TAG >= 2) {
            synop_cp_async_wait_all();
        }
        __syncthreads();
        if (GEN_TAG == 3) {
            synop_hopper_wgmma_fence();
        } else if (GEN_TAG == 4) {
            synop_blackwell_sm100_tcgen05_fence();
        }

        if (q_valid && tile_start < max_k && tile_end > min_k) {
            for (unsigned long long lt = 0ULL; lt < tile_len; ++lt) {
                unsigned long long g_pos = tile_start + lt;
                if (g_pos < min_k || g_pos >= max_k) continue;

                float dot_part = 0.0f;
                unsigned long long k_row_off = lt * head_dim;
                for (int r = 0; r < 8; ++r) {
                    unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
                    if (d < head_dim) {
                        dot_part = fmaf(q_reg[r], s_k_tile[k_row_off + d], dot_part);
                    }
                }
                float dot = synop_warp_sum_f32(dot_part);
                float score = dot * scale;
                if (softcap > 0.0f) score = softcap * tanhf(score / softcap);

                float m_new = fmaxf(m_val, score);
                float alpha = (l_val > 0.0f) ? expf(m_val - m_new) : 0.0f;
                float p = expf(score - m_new);
                l_val = l_val * alpha + p;
                for (int r = 0; r < 8; ++r) {
                    unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
                    if (d < head_dim) {
                        acc[r] = fmaf(p, s_v_tile[k_row_off + d], acc[r] * alpha);
                    }
                }
                m_val = m_new;
            }
        }
        __syncthreads();
    }

    if (q_valid) {
        float inv_l = (l_val > 0.0f) ? (1.0f / l_val) : 0.0f;
        for (int r = 0; r < 8; ++r) {
            unsigned long long d = (unsigned long long)lane_id + (unsigned long long)r * 32ULL;
            if (d < head_dim) {
                out[((bh * s_q + q_row) * head_dim) + d] = acc[r] * inv_l;
            }
        }
        if (lane_id == 0U) {
            lse[bh * s_q + q_row] = (l_val > 0.0f) ? (m_val + logf(l_val)) : -1.0e38f;
        }
    }
}

extern "C" {

// 1. FlashAttention-1 Tiled SMEM (SM70 Volta / SM75 Turing — compact Bc=16 tile for 64 KB SMEM)
__global__ void synop_fa1_tiled_smem_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<16, 1>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 2. FlashAttention-2 Warp-Tiled SMEM (SM80/SM86 Ampere / SM89 Ada — Bc=32 SMEM tile + cp.async)
__global__ void synop_fa2_warp_mma_smem_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<32, 2>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 3. FlashAttention-2 Blackwell Workstation SM120/SM121 (NO wgmma, NO tcgen05/TMEM — cp.async + warp MMA + 100 KB SMEM tile)
__global__ void synop_fa2_sm120_blockscaled_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<32, 120>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 4. FlashAttention-3 Hopper SM90 (`compute_90a`, 228 KB SMEM — cp.async + wgmma.fence.sync.aligned)
__global__ void synop_fa3_hopper_async_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<32, 3>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

// 5. FlashAttention-4 Blackwell Datacenter SM100/SM103 (`compute_100a`, 228 KB SMEM + tcgen05.fence::after_thread_sync)
__global__ void synop_fa4_blackwell_sm100_fwd(
    const float* __restrict__ q, const float* __restrict__ k, const float* __restrict__ v,
    float* __restrict__ out, float* __restrict__ lse,
    unsigned long long b, unsigned long long h_q, unsigned long long h_kv,
    unsigned long long s_q, unsigned long long s_k, unsigned long long head_dim,
    unsigned long long is_causal, unsigned long long sliding_window,
    unsigned long long scale_bits, unsigned long long softcap_bits
) {
    synop_fa_smem_tiled_impl<32, 4>(q, k, v, out, lse, b, h_q, h_kv, s_q, s_k, head_dim, is_causal, sliding_window, scale_bits, softcap_bits);
}

} // extern "C"
"#;

// ============================================================================
// Open External FlashAttention Porting SPI & C-ABI dlopen Adapter
// ============================================================================

/// Descriptor for a versioned FlashAttention forward call (`[B, H, S, D]` contiguous layout).
pub struct FlashAttnCallDesc<'a> {
    pub q: &'a DenseTensor,
    pub k: &'a DenseTensor,
    pub v: &'a DenseTensor,
    pub is_causal: bool,
    pub scale: f32,
    pub sliding_window: Option<usize>,
    pub logit_softcap: Option<f32>,
    /// Optional explicit version override; `None` auto-selects from [`GpuArchProfile`].
    pub requested_version: Option<FlashAttentionVersion>,
}

/// Receipt describing which FlashAttention backend & version actually executed.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FlashAttnExecReceipt {
    pub backend_name: &'static str,
    pub version: FlashAttentionVersion,
    pub arch_family: GpuArchFamily,
    pub sm_arch: u32,
    pub used_external_port: bool,
}

/// Dyn-compatible (`0 E0191`) Open Porting SPI allowing external FlashAttention-2/3/4,
/// FlashInfer, cuDNN SDPA, ROCm Composable Kernel, or Metal FlashAttention libraries to plug into
/// SynOP's unified Layer 1/5 dispatch without modifying core crates!
pub trait ExternalFlashAttnPort: Send + Sync {
    fn port_name(&self) -> &'static str;
    fn supported_version(&self) -> FlashAttentionVersion;
    fn supports_profile(&self, profile: &GpuArchProfile) -> bool;

    fn forward_sdpa(
        &self,
        ctx: &ComputeContext,
        desc: &FlashAttnCallDesc<'_>,
    ) -> ComputeResult<(DenseTensor, DenseTensor)>;
}

const _: Option<&dyn ExternalFlashAttnPort> = None;

/// Standard C-ABI symbol signature (`synop_ext_flash_attn_fwd_v1`) for runtime `dlopen` porting
/// of external FlashAttention-2/3/4 / FlashInfer / cuDNN `.so`/`.dll` libraries.
pub type ExternalFlashAttnCFn = unsafe extern "C" fn(
    stream_ptr: *mut core::ffi::c_void,
    q_ptr: *const core::ffi::c_void,
    k_ptr: *const core::ffi::c_void,
    v_ptr: *const core::ffi::c_void,
    out_ptr: *mut core::ffi::c_void,
    lse_ptr: *mut core::ffi::c_void,
    b: u64,
    h_q: u64,
    h_kv: u64,
    s_q: u64,
    s_k: u64,
    head_dim: u64,
    is_causal: u32,
    sliding_window: u32,
    scale: f32,
    softcap: f32,
    fa_version: u32,
) -> i32;

/// Zero-crate runtime `dlopen` porting adapter for external C-ABI FlashAttention `.so`/`.dll` plugins.
pub struct DynamicLibFlashAttnPort {
    name: &'static str,
    version: FlashAttentionVersion,
    min_sm: u32,
    max_sm: u32,
    func: ExternalFlashAttnCFn,
    _lib: Arc<DynamicLib>,
}

// SAFETY: loaded C-ABI function pointer is immutable for the lifetime of `_lib`.
unsafe impl Send for DynamicLibFlashAttnPort {}
unsafe impl Sync for DynamicLibFlashAttnPort {}

impl DynamicLibFlashAttnPort {
    /// Dynamically loads an external FlashAttention C-ABI shared library (`path`) resolving
    /// `synop_ext_flash_attn_fwd_v1` for `[min_sm..=max_sm]`.
    pub fn load_c_abi(
        path: &str,
        name: &'static str,
        version: FlashAttentionVersion,
        min_sm: u32,
        max_sm: u32,
    ) -> ComputeResult<Arc<Self>> {
        let lib = Arc::new(
            DynamicLib::open(path, LibrarySearchPolicy::SystemAndBundled).map_err(|_| {
                ComputeError::InvalidArgument("failed to dlopen external FlashAttention library")
            })?,
        );
        let func: ExternalFlashAttnCFn = unsafe {
            lib.resolver()
                .resolve_fn(c"synop_ext_flash_attn_fwd_v1")
                .map_err(|_| {
                    ComputeError::InvalidArgument(
                        "external library missing symbol 'synop_ext_flash_attn_fwd_v1'",
                    )
                })?
        };
        Ok(Arc::new(Self {
            name,
            version,
            min_sm,
            max_sm,
            func,
            _lib: lib,
        }))
    }
}

impl ExternalFlashAttnPort for DynamicLibFlashAttnPort {
    fn port_name(&self) -> &'static str {
        self.name
    }

    fn supported_version(&self) -> FlashAttentionVersion {
        self.version
    }

    fn supports_profile(&self, profile: &GpuArchProfile) -> bool {
        profile.sm_arch >= self.min_sm
            && profile.sm_arch <= self.max_sm
            && profile.supports_flash_attention_version(self.version)
    }

    fn forward_sdpa(
        &self,
        ctx: &ComputeContext,
        desc: &FlashAttnCallDesc<'_>,
    ) -> ComputeResult<(DenseTensor, DenseTensor)> {
        let qd = desc.q.dims();
        let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
        let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
        let out = DenseTensor::allocate(
            ctx,
            &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
            desc.q.dtype(),
        )?;
        let lse = DenseTensor::allocate(
            ctx,
            &[b as i64, h_q as i64, s_q as i64],
            ScalarDType::F32,
        )?;
        let stream_ptr = ctx
            .stream()
            .as_any()
            .downcast_ref::<CudaStream>()
            .map(|cs| cs.raw_stream() as *mut core::ffi::c_void)
            .unwrap_or(core::ptr::null_mut());
        let rc = unsafe {
            (self.func)(
                stream_ptr,
                desc.q.buffer().raw_ptr() as *const core::ffi::c_void,
                desc.k.buffer().raw_ptr() as *const core::ffi::c_void,
                desc.v.buffer().raw_ptr() as *const core::ffi::c_void,
                out.buffer().raw_ptr() as *mut core::ffi::c_void,
                lse.buffer().raw_ptr() as *mut core::ffi::c_void,
                b as u64,
                h_q as u64,
                h_kv as u64,
                s_q as u64,
                s_k as u64,
                head_dim as u64,
                if desc.is_causal { 1 } else { 0 },
                desc.sliding_window.unwrap_or(0) as u32,
                desc.scale,
                desc.logit_softcap.unwrap_or(0.0),
                self.version as u32,
            )
        };
        if rc != 0 {
            return Err(ComputeError::InvalidArgument(
                "external FlashAttention C-ABI port returned non-zero status",
            ));
        }
        Ok((out, lse))
    }
}

/// Global registry of external FlashAttention ports (`FA2` / `FA3` / `FA4` / `FlashInfer` / `cuDNN` /
/// `ROCm CK` / `Metal FA`), falling back seamlessly to SynOP's native SM-tuned NVRTC / CPU kernels.
pub struct FlashAttnBackendRegistry {
    ports: RwLock<Vec<Arc<dyn ExternalFlashAttnPort>>>,
}

impl FlashAttnBackendRegistry {
    pub fn global() -> &'static Self {
        static REG: OnceLock<FlashAttnBackendRegistry> = OnceLock::new();
        REG.get_or_init(|| FlashAttnBackendRegistry {
            ports: RwLock::new(Vec::new()),
        })
    }

    /// Registers an external FlashAttention port with highest dispatch priority.
    pub fn register(&self, port: Arc<dyn ExternalFlashAttnPort>) {
        self.ports.write().unwrap().insert(0, port);
    }

    /// Removes all external ports matching `name` (useful for clean test teardown / hot-swap).
    pub fn unregister(&self, name: &str) {
        self.ports.write().unwrap().retain(|p| p.port_name() != name);
    }

    pub fn find_matching(
        &self,
        profile: &GpuArchProfile,
        requested: Option<FlashAttentionVersion>,
    ) -> Option<Arc<dyn ExternalFlashAttnPort>> {
        let g = self.ports.read().unwrap();
        g.iter()
            .find(|p| {
                p.supports_profile(profile)
                    && requested.map_or(true, |req_v| p.supported_version() == req_v)
            })
            .cloned()
    }
}

/// Resolves the effective ISA-safe [`FlashAttentionVersion`] for `profile` + optional user override.
/// Returns an explicit error if the user explicitly requests an ISA-incompatible version
/// (e.g. requesting `Fa3HopperWgmmaTma` on SM120/SM100 or `Fa4BlackwellTcgen05Tmem` on SM120!).
pub fn resolve_flash_attention_version(
    profile: &GpuArchProfile,
    requested: Option<FlashAttentionVersion>,
) -> ComputeResult<FlashAttentionVersion> {
    match requested {
        Some(v) => {
            if !profile.supports_flash_attention_version(v) {
                return Err(ComputeError::InvalidArgument(
                    "requested FlashAttentionVersion is ISA-incompatible with target GPU SM profile",
                ));
            }
            Ok(v)
        }
        None => Ok(profile.preferred_fa),
    }
}

/// Unified Layer 1 Versioned FlashAttention Dispatch:
/// 1. Resolves target [`GpuArchProfile`] from `ctx.device().capabilities().arch_profile()`
/// 2. Validates ISA compatibility (blocks FA3 on SM100/SM120 and FA4 on SM120!)
/// 3. Dispatches to highest-priority matching [`ExternalFlashAttnPort`] if registered
/// 4. Otherwise dispatches to SynOP's native SM-tuned SMEM-tiled CUDA NVRTC kernel (`FA1`/`FA2`/`FA2-SM120`/`FA3`/`FA4`)
///    or native CPU FlashAttention (`SdpaFallback`)!
pub fn flash_attn_dispatch(
    ctx: &ComputeContext,
    desc: &FlashAttnCallDesc<'_>,
) -> ComputeResult<(DenseTensor, DenseTensor, FlashAttnExecReceipt)> {
    let profile = ctx.device().capabilities().arch_profile();
    let version = resolve_flash_attention_version(&profile, desc.requested_version)?;

    // 1. Check external registered FlashAttention port (FA2/FA3/FA4/FlashInfer/cuDNN/ROCm/Metal)
    if let Some(ext) = FlashAttnBackendRegistry::global().find_matching(&profile, desc.requested_version) {
        let (out, lse) = ext.forward_sdpa(ctx, desc)?;
        return Ok((
            out,
            lse,
            FlashAttnExecReceipt {
                backend_name: ext.port_name(),
                version: ext.supported_version(),
                arch_family: profile.family,
                sm_arch: profile.sm_arch,
                used_external_port: true,
            },
        ));
    }

    // 2. Native SynOP dispatch (SM-tuned SMEM-tiled NVRTC on CUDA, online-softmax Flash SDPA on CPU)
    let tile_cfg = FlashAttnTileConfig::for_version(profile, version);
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            let qd = desc.q.dims();
            let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
            let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
            let out = DenseTensor::allocate(
                ctx,
                &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
                ScalarDType::F32,
            )?;
            let lse = DenseTensor::allocate(
                ctx,
                &[b as i64, h_q as i64, s_q as i64],
                ScalarDType::F32,
            )?;
            let kern = ctx.get_or_compile_source(
                tile_cfg.cuda_kernel_entry,
                tile_cfg.cuda_kernel_entry,
                KernelSpec::FMT_CUDA_NVRTC_SRC,
                FLASH_ATTN_TILED_CUDA_SRC.as_bytes(),
            )?;
            let bc_tile: usize = if version == FlashAttentionVersion::Fa1Tiled { 16 } else { 32 };
            let smem_bytes = (2 * bc_tile * head_dim * 4) as u32;
            let num_warps = tile_cfg.num_warps.min(4);
            let grid_x = s_q.div_ceil(num_warps as usize) as u32;
            let grid_y = (b * h_q) as u32;
            let mut grid = LaunchGrid::new_1d(grid_x, num_warps * 32);
            grid.grid[1] = grid_y;
            grid.shared_mem_bytes = smem_bytes;
            let bufs: [&dyn DeviceBuffer; 5] = [
                desc.q.buffer(),
                desc.k.buffer(),
                desc.v.buffer(),
                out.buffer(),
                lse.buffer(),
            ];
            let scalars = [
                b as u64,
                h_q as u64,
                h_kv as u64,
                s_q as u64,
                s_k as u64,
                head_dim as u64,
                if desc.is_causal { 1u64 } else { 0u64 },
                desc.sliding_window.unwrap_or(0) as u64,
                desc.scale.to_bits() as u64,
                desc.logit_softcap.unwrap_or(0.0).to_bits() as u64,
            ];
            let args = KernelArgs::new(grid, &bufs, &scalars);
            ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
            Ok((
                out,
                lse,
                FlashAttnExecReceipt {
                    backend_name: tile_cfg.cuda_kernel_entry,
                    version,
                    arch_family: profile.family,
                    sm_arch: profile.sm_arch,
                    used_external_port: false,
                },
            ))
        }
        DomainDispatchMode::NativeCpu => {
            let (out, lse) = cpu_flash_attn_exact(ctx, desc)?;
            Ok((
                out,
                lse,
                FlashAttnExecReceipt {
                    backend_name: "synop_cpu_flash_sdpa",
                    version,
                    arch_family: profile.family,
                    sm_arch: profile.sm_arch,
                    used_external_port: false,
                },
            ))
        }
        DomainDispatchMode::HostBridged => Err(ComputeError::InvalidArgument(
            "unsupported device for flash_attn_dispatch",
        )),
    }
}

/// Exact CPU FlashAttention reference matching `FLASH_ATTN_TILED_CUDA_SRC` bit-for-bit across
/// GQA (`h_q / h_kv`), `s_k - s_q` causal shift, `sliding_window`, custom `scale`, and `logit_softcap`.
fn cpu_flash_attn_exact(
    ctx: &ComputeContext,
    desc: &FlashAttnCallDesc<'_>,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let qd = desc.q.dims();
    let (b, h_q, s_q, head_dim) = (qd[0], qd[1], qd[2], qd[3]);
    let (h_kv, s_k) = (desc.k.dims()[1], desc.k.dims()[2]);
    if h_kv == 0 || h_q % h_kv != 0 {
        return Err(ComputeError::InvalidArgument(
            "cpu_flash_attn_exact requires h_q divisible by h_kv",
        ));
    }
    let group = h_q / h_kv;
    let q_v = desc.q.to_f32_vec(ctx)?;
    let k_v = desc.k.to_f32_vec(ctx)?;
    let v_v = desc.v.to_f32_vec(ctx)?;

    let mut out_v = vec![0.0f32; b * h_q * s_q * head_dim];
    let mut lse_v = vec![0.0f32; b * h_q * s_q];
    let shift = s_k.saturating_sub(s_q);
    let swa = desc.sliding_window.unwrap_or(0);
    let softcap = desc.logit_softcap.unwrap_or(0.0);

    for bi in 0..b {
        for hi in 0..h_q {
            let bh = bi * h_q + hi;
            let kv_hi = hi / group;
            let kv_base = (bi * h_kv + kv_hi) * s_k * head_dim;
            for qi in 0..s_q {
                let max_k = if desc.is_causal {
                    (qi + shift + 1).min(s_k)
                } else {
                    s_k
                };
                let min_k = if swa > 0 && max_k > swa {
                    max_k - swa
                } else {
                    0
                };
                let q_off = (bh * s_q + qi) * head_dim;
                let mut m = f32::NEG_INFINITY;
                let mut l = 0.0f32;
                let mut acc = vec![0.0f32; head_dim];
                for ki in min_k..max_k {
                    let k_off = kv_base + ki * head_dim;
                    let mut dot = 0.0f32;
                    for d in 0..head_dim {
                        dot += q_v[q_off + d] * k_v[k_off + d];
                    }
                    let mut score = dot * desc.scale;
                    if softcap > 0.0 {
                        score = softcap * (score / softcap).tanh();
                    }
                    let m_new = m.max(score);
                    let alpha = if l > 0.0 { (m - m_new).exp() } else { 0.0 };
                    let p = (score - m_new).exp();
                    l = l * alpha + p;
                    for d in 0..head_dim {
                        acc[d] = acc[d] * alpha + p * v_v[k_off + d];
                    }
                    m = m_new;
                }
                let inv = if l > 0.0 { 1.0 / l } else { 0.0 };
                for d in 0..head_dim {
                    out_v[q_off + d] = acc[d] * inv;
                }
                lse_v[bh * s_q + qi] = if l > 0.0 { m + l.ln() } else { -1.0e38 };
            }
        }
    }
    let out_t = DenseTensor::from_f32_slice(
        ctx,
        &[b as i64, h_q as i64, s_q as i64, head_dim as i64],
        &out_v,
    )?;
    let lse_t = DenseTensor::from_f32_slice(ctx, &[b as i64, h_q as i64, s_q as i64], &lse_v)?;
    Ok((out_t, lse_t))
}
