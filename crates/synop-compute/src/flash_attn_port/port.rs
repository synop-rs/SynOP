//! SM-specific FlashAttention tile configuration, external porting SPI, C-ABI `dlopen`
//! adapter, and global backend registry.

use std::sync::{Arc, OnceLock, RwLock};

use synop_dtype::ScalarDType;
use synop_hal::pal::{DynamicLib, LibrarySearchPolicy};
use synop_hal::{CudaStream, FlashAttentionVersion, GpuArchFamily, GpuArchProfile};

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
        // SAFETY: `lib` was successfully opened via `DynamicLib::open` and stays alive in `_lib`;
        // the resolved symbol is required to match `ExternalFlashAttnCFn`'s C-ABI signature.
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
        // SAFETY: `self.func` is valid for the lifetime of `self._lib`; all input/output device
        // pointers come from live `DenseTensor` buffers whose dimensions match `(b, h_q, h_kv, s_q, s_k, head_dim)`.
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
        self.ports
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(0, port);
    }

    /// Removes all external ports matching `name` (useful for clean test teardown / hot-swap).
    pub fn unregister(&self, name: &str) {
        self.ports
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .retain(|p| p.port_name() != name);
    }

    pub fn find_matching(
        &self,
        profile: &GpuArchProfile,
        requested: Option<FlashAttentionVersion>,
    ) -> Option<Arc<dyn ExternalFlashAttnPort>> {
        let g = self.ports.read().unwrap_or_else(|e| e.into_inner());
        g.iter()
            .find(|p| {
                p.supports_profile(profile)
                    && requested.map_or(true, |req_v| p.supported_version() == req_v)
            })
            .cloned()
    }
}
