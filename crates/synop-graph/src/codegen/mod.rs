//! Phase J3: Unified Multi-Target Codegen SPI (`RegionCodegenBackend`, `CodegenRegistry`) +
//! `TileScheduleSpec` + Zero-Branch `AttentionMaskPredicate` Specialization.
//!
//! Lowers ONE target-agnostic [`FusedRegionIr`] into 7 real accelerator/host targets with
//! zero external crates:
//! 1. `X86_64Avx2Wx` (`KernelSpec::FMT_CPU_JIT_WX`) — native x86_64 AVX2+FMA machine code
//! 2. `CudaC` (`KernelSpec::FMT_CUDA_NVRTC_SRC`) — NVRTC CUDA C with warp-shuffle reduction
//! 3. `CudaPtx` (`KernelSpec::FMT_CUDA_PTX`) — PTX ISA 8.0 assembly for elementwise regions
//! 4. `RocmHip` (`KernelSpec::FMT_ROCM_HIPRTC_SRC`) — wavefront-adaptive HIP C++
//! 5. `MetalMsl` (`KernelSpec::FMT_METAL_MSL`) — Apple Metal Shading Language (`simd_sum`)
//! 6. `WebGpuWgsl` (`KernelSpec::FMT_OOT_CUSTOM`) — WebGPU WGSL compute shader
//! 7. `VulkanSpirv` (`KernelSpec::FMT_VULKAN_SPIRV`) — spec-compliant SPIR-V 1.5 binary words
//! 8. `PortableC99` (`KernelSpec::FMT_OOT_CUSTOM`) — standalone C99 matching `CpuJitEntryFn` ABI

mod c_family;
mod spirv;
mod wgsl;

pub use spirv::verify_spirv_binary;

use std::collections::HashMap;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeError, ComputeResult};
use synop_hal::{DeviceKind, GpuArchProfile, KernelSpec};

use crate::fusion::{FusedRegionIr, FusedRegionKind};
use crate::x86_jit::emit_x86_64_avx2_kernel;

use c_family::{
    emit_cuda_or_hip_source, emit_cuda_ptx_source, emit_metal_msl_source, emit_portable_c99_source,
};
use spirv::emit_vulkan_spirv_binary;
use wgsl::emit_wgsl_source;

/// Concrete code-generation target supported by SynOP's unified JIT backend SPI.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CodegenTarget {
    X86_64Avx2Wx,
    CudaC { sm_arch: u32 },
    CudaPtx { sm_arch: u32 },
    RocmHip,
    MetalMsl,
    WebGpuWgsl,
    VulkanSpirv,
    PortableC99,
}

impl CodegenTarget {
    /// Returns the default runtime-compilable GPU/accelerator [`CodegenTarget`] for a [`DeviceKind`],
    /// or `None` for CPU / non-JIT targets.
    pub const fn default_for_device(kind: DeviceKind) -> Option<Self> {
        match kind {
            DeviceKind::CUDA => Some(Self::CudaC { sm_arch: 89 }),
            DeviceKind::ROCM => Some(Self::RocmHip),
            DeviceKind::METAL => Some(Self::MetalMsl),
            DeviceKind::VULKAN => Some(Self::VulkanSpirv),
            DeviceKind::WEBGPU => Some(Self::WebGpuWgsl),
            _ => None,
        }
    }

    pub const fn device_kind(self) -> DeviceKind {
        match self {
            Self::X86_64Avx2Wx | Self::PortableC99 => DeviceKind::CPU,
            Self::CudaC { .. } | Self::CudaPtx { .. } => DeviceKind::CUDA,
            Self::RocmHip => DeviceKind::ROCM,
            Self::MetalMsl => DeviceKind::METAL,
            Self::VulkanSpirv => DeviceKind::VULKAN,
            Self::WebGpuWgsl => DeviceKind::WEBGPU,
        }
    }

    pub const fn hal_format_tag(self) -> u8 {
        match self {
            Self::X86_64Avx2Wx => KernelSpec::FMT_CPU_JIT_WX,
            Self::CudaC { .. } => KernelSpec::FMT_CUDA_NVRTC_SRC,
            Self::CudaPtx { .. } => KernelSpec::FMT_CUDA_PTX,
            Self::RocmHip => KernelSpec::FMT_ROCM_HIPRTC_SRC,
            Self::MetalMsl => KernelSpec::FMT_METAL_MSL,
            Self::VulkanSpirv => KernelSpec::FMT_VULKAN_SPIRV,
            Self::WebGpuWgsl | Self::PortableC99 => KernelSpec::FMT_OOT_CUSTOM,
        }
    }

    pub const fn tag_u8(self) -> u8 {
        match self {
            Self::X86_64Avx2Wx => 0,
            Self::CudaC { .. } => 1,
            Self::CudaPtx { .. } => 2,
            Self::RocmHip => 3,
            Self::MetalMsl => 4,
            Self::WebGpuWgsl => 5,
            Self::VulkanSpirv => 6,
            Self::PortableC99 => 7,
        }
    }

    pub const fn canonical_name(self) -> &'static str {
        match self {
            Self::X86_64Avx2Wx => "x86_64_avx2_wx",
            Self::CudaC { .. } => "cuda_c_nvrtc",
            Self::CudaPtx { .. } => "cuda_ptx",
            Self::RocmHip => "rocm_hip",
            Self::MetalMsl => "metal_msl",
            Self::WebGpuWgsl => "webgpu_wgsl",
            Self::VulkanSpirv => "vulkan_spirv",
            Self::PortableC99 => "portable_c99",
        }
    }
}

/// Declarative tile & threadblock schedule synthesized for a `(CodegenTarget, FusedRegionKind)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TileScheduleSpec {
    pub block_threads: u32,
    pub vector_width: u32,
    pub unroll_factor: u32,
    pub tile_rows: u32,
    pub tile_cols: u32,
    pub use_shared_mem: bool,
}

impl TileScheduleSpec {
    /// Auto-derives a hardware-aware schedule from `target`, optional `gpu_profile`, and `kind`.
    pub fn auto_select(
        target: CodegenTarget,
        gpu_profile: Option<&GpuArchProfile>,
        kind: &FusedRegionKind,
    ) -> Self {
        let is_row_reduce = matches!(kind, FusedRegionKind::RowRmsNormFused { .. });
        match target {
            CodegenTarget::X86_64Avx2Wx => Self {
                block_threads: 1,
                vector_width: 8,
                unroll_factor: 1,
                tile_rows: 1,
                tile_cols: 8,
                use_shared_mem: false,
            },
            CodegenTarget::PortableC99 => Self {
                block_threads: 1,
                vector_width: 4,
                unroll_factor: 4,
                tile_rows: 1,
                tile_cols: 16,
                use_shared_mem: false,
            },
            CodegenTarget::CudaC { sm_arch } | CodegenTarget::CudaPtx { sm_arch } => {
                let eff_sm = gpu_profile.map(|p| p.sm_arch).unwrap_or(sm_arch);
                let block_threads = if is_row_reduce {
                    if eff_sm >= 90 { 512 } else { 256 }
                } else {
                    256
                };
                Self {
                    block_threads,
                    vector_width: if eff_sm >= 80 { 4 } else { 1 },
                    unroll_factor: 4,
                    tile_rows: 1,
                    tile_cols: block_threads,
                    use_shared_mem: is_row_reduce,
                }
            }
            CodegenTarget::RocmHip => Self {
                block_threads: 256,
                vector_width: 4,
                unroll_factor: 4,
                tile_rows: 1,
                tile_cols: 256,
                use_shared_mem: is_row_reduce,
            },
            CodegenTarget::MetalMsl => Self {
                block_threads: if is_row_reduce { 256 } else { 128 },
                vector_width: 4,
                unroll_factor: 2,
                tile_rows: 1,
                tile_cols: 256,
                use_shared_mem: is_row_reduce,
            },
            CodegenTarget::WebGpuWgsl | CodegenTarget::VulkanSpirv => Self {
                block_threads: if is_row_reduce { 128 } else { 64 },
                vector_width: 1,
                unroll_factor: 1,
                tile_rows: 1,
                tile_cols: 128,
                use_shared_mem: is_row_reduce,
            },
        }
    }
}

/// Compile-time specialized zero-branch attention mask & epilogue predicate covering all 5 SynOP
/// attention topologies (Causal, Bidirectional, SlidingWindow, BlockDiffusion, TiDAR Hybrid).
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum AttentionMaskPredicate {
    Causal,
    Bidirectional,
    SlidingWindow { window_size: usize },
    BlockDiffusion { block_size: usize },
    HybridPrefixBidirectional { prefix_len: usize, block_len: usize },
}

impl AttentionMaskPredicate {
    /// Emits a zero-runtime-branch C/CUDA/HIP/MSL/WGSL boolean expression over `(q, k)`.
    pub fn emit_expr(self, q_var: &str, k_var: &str) -> String {
        match self {
            Self::Causal => format!("({k_var} <= {q_var})"),
            Self::Bidirectional => "true".to_owned(),
            Self::SlidingWindow { window_size } => {
                format!("({k_var} <= {q_var} && ({q_var} - {k_var}) < {window_size}u)")
            }
            Self::BlockDiffusion { block_size } => {
                let bs = block_size.max(1);
                format!("(({k_var} / {bs}u) <= ({q_var} / {bs}u))")
            }
            Self::HybridPrefixBidirectional {
                prefix_len,
                block_len,
            } => {
                let bl = block_len.max(1);
                format!(
                    "(({q_var} < {prefix_len}u) ? ({k_var} <= {q_var}) : (({k_var} < {prefix_len}u) || ((({k_var} - {prefix_len}u) / {bl}u) <= (({q_var} - {prefix_len}u) / {bl}u))))"
                )
            }
        }
    }

    /// Emits a specialized attention score epilogue (scale + optional Gemma2/DiffusionGemma Softcap
    /// + compile-time mask predicate) for any C-family or WGSL target!
    pub fn emit_score_epilogue(
        self,
        score_var: &str,
        scale: f32,
        softcap: Option<f32>,
        q_var: &str,
        k_var: &str,
        wgsl: bool,
    ) -> String {
        let scaled = format!("({score_var} * {scale:.8}f)");
        let capped = match softcap {
            Some(cap) if cap > 0.0 => {
                let inv_cap = 1.0f32 / cap;
                if wgsl {
                    format!("({cap:.8}f * tanh({scaled} * {inv_cap:.8}f))")
                } else {
                    format!("({cap:.8}f * tanhf({scaled} * {inv_cap:.8}f))")
                }
            }
            _ => scaled,
        };
        if wgsl {
            let cond = match self {
                Self::HybridPrefixBidirectional {
                    prefix_len,
                    block_len,
                } => {
                    let bl = block_len.max(1);
                    format!(
                        "(({q_var} < {prefix_len}u && {k_var} <= {q_var}) || ({q_var} >= {prefix_len}u && ({k_var} < {prefix_len}u || (({k_var} - {prefix_len}u) / {bl}u) <= (({q_var} - {prefix_len}u) / {bl}u))))"
                    )
                }
                _ => self.emit_expr(q_var, k_var),
            };
            format!("select(-3.4028234e38f, {capped}, {cond})")
        } else {
            let cond = self.emit_expr(q_var, k_var);
            format!("(({cond}) ? ({capped}) : (-3.4028234e38f))")
        }
    }
}

/// Target-independent emitted kernel artifact ready for L0 `KernelSpec` or AOT container storage.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EmittedKernelArtifact {
    pub target: CodegenTarget,
    pub entry_point: String,
    pub fingerprint: u64,
    pub hal_format_tag: u8,
    pub schedule: TileScheduleSpec,
    /// Raw machine code, SPIR-V binary bytes, or UTF-8 source bytes.
    pub payload: Vec<u8>,
}

impl EmittedKernelArtifact {
    /// Returns UTF-8 source text for source-based targets (`CudaC`, `CudaPtx`, `RocmHip`,
    /// `MetalMsl`, `WebGpuWgsl`, `PortableC99`).
    pub fn as_source_str(&self) -> Option<&str> {
        match self.target {
            CodegenTarget::X86_64Avx2Wx | CodegenTarget::VulkanSpirv => None,
            _ => core::str::from_utf8(&self.payload).ok(),
        }
    }

    /// Borrows this artifact as a zero-allocation L0 [`KernelSpec`].
    pub fn as_kernel_spec(&self, max_args: u8) -> KernelSpec<'_> {
        KernelSpec::new(
            &self.entry_point,
            &self.entry_point,
            self.target.device_kind(),
            self.hal_format_tag,
            &self.payload,
        )
        .with_max_args(max_args)
    }
}

/// Pluggable SPI for lowering [`FusedRegionIr`] to any accelerator or host target.
pub trait RegionCodegenBackend: Send + Sync + 'static {
    fn target(&self) -> CodegenTarget;
    fn emit_region(
        &self,
        region: &FusedRegionIr,
        schedule: TileScheduleSpec,
    ) -> ComputeResult<EmittedKernelArtifact>;
}

// ============================================================================
// Pluggable Global `CodegenRegistry`
// ============================================================================

struct BuiltinCodegen(CodegenTarget);

impl RegionCodegenBackend for BuiltinCodegen {
    fn target(&self) -> CodegenTarget {
        self.0
    }

    fn emit_region(
        &self,
        region: &FusedRegionIr,
        schedule: TileScheduleSpec,
    ) -> ComputeResult<EmittedKernelArtifact> {
        match self.0 {
            CodegenTarget::X86_64Avx2Wx => {
                let fp = region.structural_fingerprint();
                let payload = emit_x86_64_avx2_kernel(region)?;
                Ok(EmittedKernelArtifact {
                    target: self.0,
                    entry_point: format!("synop_jit_x86_{fp:016x}"),
                    fingerprint: fp,
                    hal_format_tag: self.0.hal_format_tag(),
                    schedule,
                    payload,
                })
            }
            CodegenTarget::CudaC { sm_arch } => emit_cuda_or_hip_source(region, schedule, sm_arch, false),
            CodegenTarget::CudaPtx { sm_arch } => emit_cuda_ptx_source(region, sm_arch, schedule),
            CodegenTarget::RocmHip => emit_cuda_or_hip_source(region, schedule, 0, true),
            CodegenTarget::MetalMsl => emit_metal_msl_source(region, schedule),
            CodegenTarget::WebGpuWgsl => emit_wgsl_source(region, schedule),
            CodegenTarget::VulkanSpirv => emit_vulkan_spirv_binary(region, schedule),
            CodegenTarget::PortableC99 => emit_portable_c99_source(region, schedule),
        }
    }
}

/// Process-global pluggable registry of [`RegionCodegenBackend`] implementations.
pub struct CodegenRegistry {
    backends: RwLock<HashMap<u8, Arc<dyn RegionCodegenBackend>>>,
}

impl CodegenRegistry {
    pub fn global() -> &'static Self {
        static REG: OnceLock<CodegenRegistry> = OnceLock::new();
        REG.get_or_init(|| {
            let mut m: HashMap<u8, Arc<dyn RegionCodegenBackend>> = HashMap::new();
            for t in [
                CodegenTarget::X86_64Avx2Wx,
                CodegenTarget::CudaC { sm_arch: 89 },
                CodegenTarget::CudaPtx { sm_arch: 89 },
                CodegenTarget::RocmHip,
                CodegenTarget::MetalMsl,
                CodegenTarget::WebGpuWgsl,
                CodegenTarget::VulkanSpirv,
                CodegenTarget::PortableC99,
            ] {
                m.insert(t.tag_u8(), Arc::new(BuiltinCodegen(t)));
            }
            Self {
                backends: RwLock::new(m),
            }
        })
    }

    pub fn register(&self, backend: Arc<dyn RegionCodegenBackend>) {
        self.backends
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(backend.target().tag_u8(), backend);
    }

    /// Emits a [`FusedRegionIr`] for `target` using auto-derived [`TileScheduleSpec`].
    pub fn emit(
        &self,
        region: &FusedRegionIr,
        target: CodegenTarget,
        gpu_profile: Option<&GpuArchProfile>,
    ) -> ComputeResult<EmittedKernelArtifact> {
        let schedule = TileScheduleSpec::auto_select(target, gpu_profile, &region.kind);
        if matches!(target, CodegenTarget::CudaPtx { .. } | CodegenTarget::CudaC { .. }) {
            return BuiltinCodegen(target).emit_region(region, schedule);
        }
        let guard = self.backends.read().unwrap_or_else(|e| e.into_inner());
        let backend = guard
            .get(&target.tag_u8())
            .cloned()
            .ok_or(ComputeError::InvalidArgument(
                "no RegionCodegenBackend registered for CodegenTarget",
            ))?;
        backend.emit_region(region, schedule)
    }
}

type DeviceFusedCacheKey = (u64, u32, u32);
type DeviceFusedCacheEntry = (Arc<dyn synop_hal::CompiledKernel>, TileScheduleSpec);
type DeviceFusedCacheMap = HashMap<DeviceFusedCacheKey, DeviceFusedCacheEntry>;
static DEVICE_FUSED_CACHE: OnceLock<RwLock<DeviceFusedCacheMap>> = OnceLock::new();

/// Device-agnostic pre-compilation of a [`FusedRegionIr`] into a cached hardware kernel
/// (CUDA NVRTC, ROCm HIPRTC, Metal MSL, Vulkan SPIR-V, WebGPU WGSL) keyed by
/// `(structural_fingerprint, device_kind, device_id)` with zero allocations on cache hits.
pub fn precompile_device_fused_region(
    ctx: &synop_compute::ComputeContext,
    region: &FusedRegionIr,
) -> ComputeResult<DeviceFusedCacheEntry> {
    let handle = ctx.device().handle();
    let target = CodegenTarget::default_for_device(handle.kind).ok_or(
        ComputeError::InvalidArgument("precompile_device_fused_region: unsupported DeviceKind"),
    )?;
    let key = (region.structural_fingerprint(), handle.kind.0, handle.id.0);
    let cache = DEVICE_FUSED_CACHE.get_or_init(|| RwLock::new(HashMap::new()));
    if let Some(hit) = cache.read().unwrap_or_else(|e| e.into_inner()).get(&key) {
        return Ok(hit.clone());
    }
    let artifact = CodegenRegistry::global().emit(region, target, None)?;
    let max_args = (region.external_inputs.len() + region.num_outputs + 2).min(255) as u8;
    let spec = artifact.as_kernel_spec(max_args);
    let compiled: Arc<dyn synop_hal::CompiledKernel> = Arc::from(ctx.device().compile_kernel(&spec)?);
    let entry = (compiled, artifact.schedule);
    cache
        .write()
        .unwrap_or_else(|e| e.into_inner())
        .insert(key, entry.clone());
    Ok(entry)
}

/// Device-agnostic execution of an arbitrary [`FusedRegionIr`] via its auto-generated hardware
/// kernel (0 intermediate VRAM tensors, 1 fused device kernel launch).
pub fn execute_device_fused_region(
    ctx: &synop_compute::ComputeContext,
    region: &FusedRegionIr,
    inputs: &[&synop_compute::DenseTensor],
    outputs: &[&synop_compute::DenseTensor],
) -> ComputeResult<()> {
    if inputs.len() != region.external_inputs.len() || outputs.len() != region.num_outputs {
        return Err(ComputeError::InvalidArgument(
            "execute_device_fused_region: input/output arity mismatch",
        ));
    }
    let (kern, schedule) = precompile_device_fused_region(ctx, region)?;
    let block = schedule.block_threads.clamp(32, 1024);
    let (dim0, dim1, grid) = match region.kind {
        FusedRegionKind::Elementwise1D { total_elems } => (
            total_elems as u64,
            1u64,
            (total_elems as u32).div_ceil(block).max(1),
        ),
        FusedRegionKind::Elementwise2D { rows, cols }
        | FusedRegionKind::RowRmsNormFused { rows, cols } => {
            (rows as u64, cols as u64, (rows as u32).max(1))
        }
    };

    let mut bufs: Vec<&dyn synop_hal::DeviceBuffer> =
        Vec::with_capacity(inputs.len() + outputs.len());
    for t in inputs {
        bufs.push(t.buffer());
    }
    for t in outputs {
        bufs.push(t.buffer());
    }
    let scalars = [dim0, dim1];
    let args = synop_hal::KernelArgs::new(
        synop_hal::LaunchGrid::new_1d(grid, block),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}

/// Backward-compatible alias for [`precompile_device_fused_region`].
pub fn precompile_cuda_fused_region(
    ctx: &synop_compute::ComputeContext,
    region: &FusedRegionIr,
) -> ComputeResult<DeviceFusedCacheEntry> {
    precompile_device_fused_region(ctx, region)
}

/// Backward-compatible alias for [`execute_device_fused_region`].
pub fn execute_cuda_fused_region(
    ctx: &synop_compute::ComputeContext,
    region: &FusedRegionIr,
    inputs: &[&synop_compute::DenseTensor],
    outputs: &[&synop_compute::DenseTensor],
) -> ComputeResult<()> {
    execute_device_fused_region(ctx, region, inputs, outputs)
}
