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

use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock, RwLock};

use synop_compute::{ComputeError, ComputeResult};
use synop_hal::{DeviceKind, GpuArchProfile, KernelSpec};

use crate::fusion::{FusedMicroOp, FusedRegionIr, FusedRegionKind};
use crate::x86_jit::emit_x86_64_avx2_kernel;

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
// Built-in Target Emitters (CUDA C, PTX, HIP, MSL, WGSL, SPIR-V Binary, C99)
// ============================================================================

#[inline]
fn f32_lit(bits: u32) -> String {
    let v = f32::from_bits(bits);
    if v.fract() == 0.0 && v.abs() < 1e7 {
        format!("{v:.1}f")
    } else {
        format!("{v:.8e}f")
    }
}

/// Emits C-family micro-op body (shared cleanly across CUDA C, ROCm HIP, Metal MSL, Portable C99).
fn emit_c_family_micro_ops(
    out: &mut String,
    ops: &[FusedMicroOp],
    indent: &str,
    flat_idx: &str,
    col_idx: &str,
    store_enabled: bool,
    is_msl: bool,
    is_c99: bool,
) {
    let f_exp = if is_msl { "exp" } else { "expf" };
    let f_tanh = if is_msl { "tanh" } else { "tanhf" };
    let f_sqrt = if is_msl { "sqrt" } else { "sqrtf" };
    let f_fabs = if is_msl { "fabs" } else { "fabsf" };
    let f_fma = if is_msl { "fma" } else { "fmaf" };
    let f_fmax = if is_msl { "max" } else { "fmaxf" };
    let f_fmin = if is_msl { "min" } else { "fminf" };
    let _ = is_c99;

    for &op in ops {
        match op {
            FusedMicroOp::LoadInput {
                dst,
                in_idx,
                broadcast_last_dim,
            } => {
                let idx = if broadcast_last_dim { col_idx } else { flat_idx };
                let _ = writeln!(out, "{indent}v[{dst}] = in{in_idx}[{idx}];");
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {};", f32_lit(bits));
            }
            FusedMicroOp::Add { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] + v[{b}];");
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] - v[{b}];");
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] * v[{b}];");
            }
            FusedMicroOp::Div { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] / v[{b}];");
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_fma}(v[{a}], v[{b}], v[{c}]);");
            }
            FusedMicroOp::Neg { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = -v[{x}];");
            }
            FusedMicroOp::Abs { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_fabs}(v[{x}]);");
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_sqrt}(v[{x}]);");
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let eps = f32_lit(eps_bits);
                let _ = writeln!(out, "{indent}v[{dst}] = 1.0f / {f_sqrt}(v[{x}] + {eps});");
            }
            FusedMicroOp::Exp { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_exp}(v[{x}]);");
            }
            FusedMicroOp::Tanh { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_tanh}(v[{x}]);");
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = 1.0f / (1.0f + {f_exp}(-v[{x}]));");
            }
            FusedMicroOp::Relu { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {f_fmax}(v[{x}], 0.0f);");
            }
            FusedMicroOp::Silu { dst, x } => {
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = v[{x}] / (1.0f + {f_exp}(-v[{x}]));"
                );
            }
            FusedMicroOp::Gelu { dst, x } => {
                let _ = writeln!(
                    out,
                    "{indent}{{ float _x = v[{x}]; float _t = {f_tanh}(0.79788456f * (_x + 0.044715f * _x * _x * _x)); v[{dst}] = 0.5f * _x * (1.0f + _t); }}"
                );
            }
            FusedMicroOp::Softcap { dst, x, cap_bits } => {
                let cap = f32_lit(cap_bits);
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = ({cap}) * {f_tanh}(v[{x}] / ({cap}));"
                );
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let lo = f32_lit(min_bits);
                let hi = f32_lit(max_bits);
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = {f_fmin}({f_fmax}(v[{x}], {lo}), {hi});"
                );
            }
            FusedMicroOp::ActBwd { dst, dy, x, op_tag } => match op_tag {
                0 => {
                    let _ = writeln!(out, "{indent}v[{dst}] = (v[{x}] > 0.0f) ? v[{dy}] : 0.0f;");
                }
                2 => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _x = v[{x}]; float _s = 1.0f / (1.0f + {f_exp}(-_x)); v[{dst}] = v[{dy}] * (_s + _x * _s * (1.0f - _s)); }}"
                    );
                }
                3 => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _s = 1.0f / (1.0f + {f_exp}(-v[{x}])); v[{dst}] = v[{dy}] * _s * (1.0f - _s); }}"
                    );
                }
                4 => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _t = {f_tanh}(v[{x}]); v[{dst}] = v[{dy}] * (1.0f - _t * _t); }}"
                    );
                }
                _ => {
                    let _ = writeln!(
                        out,
                        "{indent}{{ float _x = v[{x}]; float _x2 = _x * _x; float _t = {f_tanh}(0.79788456f * (_x + 0.044715f * _x * _x2)); v[{dst}] = v[{dy}] * (0.5f * (1.0f + _t) + 0.5f * _x * (1.0f - _t * _t) * 0.79788456f * (1.0f + 0.134145f * _x2)); }}"
                    );
                }
            },
            FusedMicroOp::StoreOutput { out_idx, src } => {
                if store_enabled {
                    let _ = writeln!(out, "{indent}out{out_idx}[{flat_idx}] = v[{src}];");
                }
            }
            FusedMicroOp::RowRmsRstd { .. } => {}
        }
    }
}

fn emit_cuda_or_hip_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
    sm_arch: u32,
    is_hip: bool,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_fused_{fp:016x}");
    let mut s = String::with_capacity(2048);
    if is_hip {
        s.push_str("#include <hip/hip_runtime.h>\n");
    }
    s.push_str("extern \"C\" {\n");
    if matches!(region.kind, FusedRegionKind::RowRmsNormFused { .. }) {
        if is_hip {
            s.push_str(
                "__device__ __forceinline__ float _synop_block_sum(float v) {\n\
                 \t__shared__ float smem[64];\n\
                 \tfor (int o = warpSize >> 1; o > 0; o >>= 1) v += __shfl_down(v, o);\n\
                 \tint lane = threadIdx.x % warpSize; int wid = threadIdx.x / warpSize;\n\
                 \tif (lane == 0) smem[wid] = v;\n\
                 \t__syncthreads();\n\
                 \tint nw = (blockDim.x + warpSize - 1) / warpSize;\n\
                 \tv = (threadIdx.x < nw) ? smem[threadIdx.x] : 0.0f;\n\
                 \tif (wid == 0) { for (int o = warpSize >> 1; o > 0; o >>= 1) v += __shfl_down(v, o); }\n\
                 \t__shared__ float tot; if (threadIdx.x == 0) tot = v; __syncthreads(); return tot;\n\
                 }\n",
            );
        } else {
            s.push_str(
                "__device__ __forceinline__ float _synop_block_sum(float v) {\n\
                 \t__shared__ float smem[32];\n\
                 \tfor (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o);\n\
                 \tint lane = threadIdx.x & 31; int wid = threadIdx.x >> 5;\n\
                 \tif (lane == 0) smem[wid] = v;\n\
                 \t__syncthreads();\n\
                 \tint nw = (blockDim.x + 31) >> 5;\n\
                 \tv = (threadIdx.x < nw) ? smem[lane] : 0.0f;\n\
                 \tif (wid == 0) { for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffffu, v, o); }\n\
                 \t__shared__ float tot; if (threadIdx.x == 0) tot = v; __syncthreads(); return tot;\n\
                 }\n",
            );
        }
    }

    let _ = write!(s, "__global__ void {entry}(");
    for i in 0..region.external_inputs.len() {
        let _ = write!(s, "const float* __restrict__ in{i}, ");
    }
    for o in 0..region.num_outputs {
        let _ = write!(s, "float* __restrict__ out{o}, ");
    }
    s.push_str("unsigned long long dim0, unsigned long long dim1) {\n");
    let n_vregs = region.num_vregs.max(1);
    let _ = writeln!(s, "\tfloat v[{n_vregs}];");

    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tunsigned long long idx = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;\n");
            s.push_str("\tif (idx >= dim0) return;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t", "idx", "idx", true, false, false);
        }
        FusedRegionKind::Elementwise2D { .. } => {
            s.push_str("\tunsigned long long r = blockIdx.x;\n\tif (r >= dim0) return;\n");
            s.push_str("\tunsigned long long base = r * dim1;\n");
            s.push_str("\tfor (unsigned long long c = threadIdx.x; c < dim1; c += blockDim.x) {\n");
            s.push_str("\t\tunsigned long long idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t", "idx", "c", true, false, false);
            s.push_str("\t}\n");
        }
        FusedRegionKind::RowRmsNormFused { .. } => {
            let (pre, barrier, post) = region.split_rms_barrier().ok_or(
                ComputeError::InvalidArgument("RowRmsNormFused missing barrier"),
            )?;
            let FusedMicroOp::RowRmsRstd {
                dst: rstd_reg,
                x: rms_in,
                eps_bits,
            } = barrier
            else {
                unreachable!()
            };
            s.push_str("\tunsigned long long r = blockIdx.x;\n\tif (r >= dim0) return;\n");
            s.push_str("\tunsigned long long base = r * dim1;\n");
            s.push_str("\tfloat ss = 0.0f;\n");
            s.push_str("\tfor (unsigned long long c = threadIdx.x; c < dim1; c += blockDim.x) {\n");
            s.push_str("\t\tunsigned long long idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", true, false, false);
            let _ = writeln!(s, "\t\tss = fmaf(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t}\n");
            let eps = f32_lit(eps_bits);
            let _ = writeln!(
                s,
                "\tfloat _rstd = rsqrtf(_synop_block_sum(ss) / (float)dim1 + {eps});"
            );
            s.push_str("\tfor (unsigned long long c = threadIdx.x; c < dim1; c += blockDim.x) {\n");
            s.push_str("\t\tunsigned long long idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", false, false, false);
            let _ = writeln!(s, "\t\tv[{rstd_reg}] = _rstd;");
            emit_c_family_micro_ops(&mut s, post, "\t\t", "idx", "c", true, false, false);
            s.push_str("\t}\n");
        }
    }
    s.push_str("}\n}\n");

    let target = if is_hip {
        CodegenTarget::RocmHip
    } else {
        CodegenTarget::CudaC { sm_arch }
    };
    Ok(EmittedKernelArtifact {
        target,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: target.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

fn emit_cuda_ptx_source(
    region: &FusedRegionIr,
    sm_arch: u32,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_ptx_{fp:016x}");
    let mut s = String::with_capacity(1024);
    let ptx_ver = if sm_arch >= 100 { "8.7" } else { "8.0" };
    let _ = writeln!(s, ".version {ptx_ver}\n.target sm_{sm_arch}\n.address_size 64\n");
    let _ = write!(s, ".visible .entry {entry}(\n");
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "\t.param .u64 p_in{i},");
    }
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "\t.param .u64 p_out{o},");
    }
    s.push_str("\t.param .u64 p_n\n)\n{\n");
    let n_v = region.num_vregs.max(1);
    let _ = writeln!(s, "\t.reg .pred %p<2>;");
    let _ = writeln!(s, "\t.reg .b32 %r<4>;");
    let _ = writeln!(s, "\t.reg .b64 %rd<8>;");
    let _ = writeln!(s, "\t.reg .f32 %f<{}>;\n", n_v + 4);
    s.push_str(
        "\tmov.u32 %r0, %ctaid.x;\n\
         \tmov.u32 %r1, %ntid.x;\n\
         \tmov.u32 %r2, %tid.x;\n\
         \tmad.lo.s32 %r0, %r0, %r1, %r2;\n\
         \tcvt.u64.u32 %rd0, %r0;\n\
         \tld.param.u64 %rd1, [p_n];\n\
         \tsetp.ge.u64 %p0, %rd0, %rd1;\n\
         \t@%p0 bra L_DONE;\n\
         \tshl.b64 %rd2, %rd0, 2;\n",
    );
    let t0 = n_v;
    let t1 = n_v + 1;
    for &op in &region.ops {
        match op {
            FusedMicroOp::LoadInput { dst, in_idx, .. } => {
                let _ = writeln!(
                    s,
                    "\tld.param.u64 %rd3, [p_in{in_idx}];\n\tadd.u64 %rd3, %rd3, %rd2;\n\tld.global.f32 %f{dst}, [%rd3];"
                );
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                let _ = writeln!(s, "\tmov.b32 %f{dst}, 0x{bits:08X};");
            }
            FusedMicroOp::Add { dst, a, b } => {
                let _ = writeln!(s, "\tadd.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let _ = writeln!(s, "\tsub.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let _ = writeln!(s, "\tmul.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Div { dst, a, b } => {
                let _ = writeln!(s, "\tdiv.rn.f32 %f{dst}, %f{a}, %f{b};");
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let _ = writeln!(s, "\tfma.rn.f32 %f{dst}, %f{a}, %f{b}, %f{c};");
            }
            FusedMicroOp::Neg { dst, x } => {
                let _ = writeln!(s, "\tneg.f32 %f{dst}, %f{x};");
            }
            FusedMicroOp::Abs { dst, x } => {
                let _ = writeln!(s, "\tabs.f32 %f{dst}, %f{x};");
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let _ = writeln!(s, "\tsqrt.rn.f32 %f{dst}, %f{x};");
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{eps_bits:08X};\n\tadd.f32 %f{t0}, %f{x}, %f{t0};\n\tsqrt.rn.f32 %f{t0}, %f{t0};\n\trcp.rn.f32 %f{dst}, %f{t0};"
                );
            }
            FusedMicroOp::Relu { dst, x } => {
                let _ = writeln!(s, "\tmov.b32 %f{t0}, 0x00000000;\n\tmax.f32 %f{dst}, %f{x}, %f{t0};");
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{min_bits:08X};\n\tmax.f32 %f{t1}, %f{x}, %f{t0};\n\tmov.b32 %f{t0}, 0x{max_bits:08X};\n\tmin.f32 %f{dst}, %f{t1}, %f{t0};"
                );
            }
            FusedMicroOp::Exp { dst, x } => {
                // exp(x) = ex2(x * log2(e))
                let log2e = core::f32::consts::LOG2_E.to_bits();
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{log2e:08X};\n\tmul.f32 %f{t0}, %f{x}, %f{t0};\n\tex2.approx.f32 %f{dst}, %f{t0};"
                );
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                let nlog2e = (-core::f32::consts::LOG2_E).to_bits();
                let one = 1.0f32.to_bits();
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{nlog2e:08X};\n\tmul.f32 %f{t0}, %f{x}, %f{t0};\n\tex2.approx.f32 %f{t0}, %f{t0};\n\tmov.b32 %f{t1}, 0x{one:08X};\n\tadd.f32 %f{t0}, %f{t0}, %f{t1};\n\trcp.rn.f32 %f{dst}, %f{t0};"
                );
            }
            FusedMicroOp::Silu { dst, x } => {
                let nlog2e = (-core::f32::consts::LOG2_E).to_bits();
                let one = 1.0f32.to_bits();
                let _ = writeln!(
                    s,
                    "\tmov.b32 %f{t0}, 0x{nlog2e:08X};\n\tmul.f32 %f{t0}, %f{x}, %f{t0};\n\tex2.approx.f32 %f{t0}, %f{t0};\n\tmov.b32 %f{t1}, 0x{one:08X};\n\tadd.f32 %f{t0}, %f{t0}, %f{t1};\n\tdiv.rn.f32 %f{dst}, %f{x}, %f{t0};"
                );
            }
            FusedMicroOp::StoreOutput { out_idx, src } => {
                let _ = writeln!(
                    s,
                    "\tld.param.u64 %rd3, [p_out{out_idx}];\n\tadd.u64 %rd3, %rd3, %rd2;\n\tst.global.f32 [%rd3], %f{src};"
                );
            }
            _ => {
                // Complex transcendentals / row barriers lower cleanly through `CudaC` NVRTC target.
                return Err(ComputeError::InvalidArgument(
                    "CudaPtx direct emitter supports Elementwise1D core/exp/sigmoid/silu ops; use CodegenTarget::CudaC for RowRmsNorm/Gelu/Softcap",
                ));
            }
        }
    }
    s.push_str("L_DONE:\n\tret;\n}\n");
    let target = CodegenTarget::CudaPtx { sm_arch };
    Ok(EmittedKernelArtifact {
        target,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: target.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

fn emit_metal_msl_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_msl_{fp:016x}");
    let mut s = String::with_capacity(2048);
    s.push_str("#include <metal_stdlib>\nusing namespace metal;\n");
    let _ = write!(s, "kernel void {entry}(\n");
    let mut bind = 0usize;
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "\tdevice const float* in{i} [[buffer({bind})]],");
        bind += 1;
    }
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "\tdevice float* out{o} [[buffer({bind})]],");
        bind += 1;
    }
    let _ = writeln!(s, "\tconstant uint2& dims [[buffer({bind})]],");
    s.push_str("\tuint gid [[thread_position_in_grid]],\n\tuint tid [[thread_index_in_threadgroup]],\n\tuint tgid [[threadgroup_position_in_grid]],\n\tuint tgsize [[threads_per_threadgroup]]) {\n");
    let n_vregs = region.num_vregs.max(1);
    let _ = writeln!(s, "\tfloat v[{n_vregs}];");
    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tif (gid >= dims.x) return;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t", "gid", "gid", true, true, false);
        }
        FusedRegionKind::Elementwise2D { .. } => {
            s.push_str("\tif (tgid >= dims.x) return;\n\tuint base = tgid * dims.y;\n");
            s.push_str("\tfor (uint c = tid; c < dims.y; c += tgsize) {\n\t\tuint idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t", "idx", "c", true, true, false);
            s.push_str("\t}\n");
        }
        FusedRegionKind::RowRmsNormFused { .. } => {
            let (pre, barrier, post) = region.split_rms_barrier().ok_or(
                ComputeError::InvalidArgument("RowRmsNormFused missing barrier"),
            )?;
            let FusedMicroOp::RowRmsRstd {
                dst: rstd_reg,
                x: rms_in,
                eps_bits,
            } = barrier
            else {
                unreachable!()
            };
            s.push_str("\tthreadgroup float smem[32];\n\tif (tgid >= dims.x) return;\n\tuint base = tgid * dims.y;\n\tfloat ss = 0.0f;\n");
            s.push_str("\tfor (uint c = tid; c < dims.y; c += tgsize) {\n\t\tuint idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", true, true, false);
            let _ = writeln!(s, "\t\tss = fma(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t}\n");
            s.push_str("\tfloat wsum = simd_sum(ss); if ((tid & 31u) == 0u) smem[tid >> 5] = wsum;\n\tthreadgroup_barrier(mem_flags::mem_threadgroup);\n");
            s.push_str("\tfloat tot = (tid < ((tgsize + 31u) >> 5)) ? smem[tid] : 0.0f; tot = simd_sum(tot);\n");
            let eps = f32_lit(eps_bits);
            let _ = writeln!(s, "\tthreadgroup float g_rstd; if (tid == 0u) g_rstd = rsqrt(tot / float(dims.y) + {eps});\n\tthreadgroup_barrier(mem_flags::mem_threadgroup);");
            s.push_str("\tfor (uint c = tid; c < dims.y; c += tgsize) {\n\t\tuint idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t", "idx", "c", false, true, false);
            let _ = writeln!(s, "\t\tv[{rstd_reg}] = g_rstd;");
            emit_c_family_micro_ops(&mut s, post, "\t\t", "idx", "c", true, true, false);
            s.push_str("\t}\n");
        }
    }
    s.push_str("}\n");
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::MetalMsl,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::MetalMsl.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

fn emit_wgsl_micro_ops(
    out: &mut String,
    ops: &[FusedMicroOp],
    indent: &str,
    flat_idx: &str,
    col_idx: &str,
    store_enabled: bool,
) {
    for &op in ops {
        match op {
            FusedMicroOp::LoadInput {
                dst,
                in_idx,
                broadcast_last_dim,
            } => {
                let idx = if broadcast_last_dim { col_idx } else { flat_idx };
                let _ = writeln!(out, "{indent}v[{dst}] = in{in_idx}[{idx}];");
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                let _ = writeln!(out, "{indent}v[{dst}] = {};", f32_lit(bits));
            }
            FusedMicroOp::Add { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] + v[{b}];");
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] - v[{b}];");
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] * v[{b}];");
            }
            FusedMicroOp::Div { dst, a, b } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{a}] / v[{b}];");
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let _ = writeln!(out, "{indent}v[{dst}] = fma(v[{a}], v[{b}], v[{c}]);");
            }
            FusedMicroOp::Neg { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = -v[{x}];");
            }
            FusedMicroOp::Abs { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = abs(v[{x}]);");
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = sqrt(v[{x}]);");
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let _ = writeln!(out, "{indent}v[{dst}] = inverseSqrt(v[{x}] + {});", f32_lit(eps_bits));
            }
            FusedMicroOp::Exp { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = exp(v[{x}]);");
            }
            FusedMicroOp::Tanh { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = tanh(v[{x}]);");
            }
            FusedMicroOp::Sigmoid { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = 1.0f / (1.0f + exp(-v[{x}]));");
            }
            FusedMicroOp::Relu { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = max(v[{x}], 0.0f);");
            }
            FusedMicroOp::Silu { dst, x } => {
                let _ = writeln!(out, "{indent}v[{dst}] = v[{x}] / (1.0f + exp(-v[{x}]));");
            }
            FusedMicroOp::Gelu { dst, x } => {
                let _ = writeln!(
                    out,
                    "{indent}let _gx_{dst} = v[{x}]; v[{dst}] = 0.5f * _gx_{dst} * (1.0f + tanh(0.79788456f * (_gx_{dst} + 0.044715f * _gx_{dst} * _gx_{dst} * _gx_{dst})));"
                );
            }
            FusedMicroOp::Softcap { dst, x, cap_bits } => {
                let cap = f32_lit(cap_bits);
                let _ = writeln!(out, "{indent}v[{dst}] = ({cap}) * tanh(v[{x}] / ({cap}));");
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let _ = writeln!(
                    out,
                    "{indent}v[{dst}] = clamp(v[{x}], {}, {});",
                    f32_lit(min_bits),
                    f32_lit(max_bits)
                );
            }
            FusedMicroOp::ActBwd { dst, dy, x, op_tag } => match op_tag {
                0 => {
                    let _ = writeln!(out, "{indent}v[{dst}] = select(0.0f, v[{dy}], v[{x}] > 0.0f);");
                }
                _ => {
                    let _ = writeln!(
                        out,
                        "{indent}let _as_{dst} = 1.0f / (1.0f + exp(-v[{x}])); v[{dst}] = v[{dy}] * _as_{dst} * (1.0f - _as_{dst});"
                    );
                }
            },
            FusedMicroOp::StoreOutput { out_idx, src } => {
                if store_enabled {
                    let _ = writeln!(out, "{indent}out{out_idx}[{flat_idx}] = v[{src}];");
                }
            }
            FusedMicroOp::RowRmsRstd { .. } => {}
        }
    }
}

fn emit_wgsl_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_wgsl_{fp:016x}");
    let mut s = String::with_capacity(2048);
    let mut b = 0usize;
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read> in{i}: array<f32>;");
        b += 1;
    }
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "@group(0) @binding({b}) var<storage, read_write> out{o}: array<f32>;");
        b += 1;
    }
    let _ = writeln!(s, "struct Dims {{ d0: u32, d1: u32 }}\n@group(0) @binding({b}) var<uniform> dims: Dims;");
    let wg = schedule.block_threads.max(1);
    if matches!(region.kind, FusedRegionKind::RowRmsNormFused { .. }) {
        let _ = writeln!(s, "var<workgroup> smem: array<f32, {wg}>;");
    }
    let _ = writeln!(
        s,
        "@compute @workgroup_size({wg})\nfn {entry}(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>, @builtin(workgroup_id) wid: vec3<u32>) {{"
    );
    let n_v = region.num_vregs.max(1);
    let _ = writeln!(s, "\tvar v: array<f32, {n_v}>;");
    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tlet idx = gid.x;\n\tif (idx >= dims.d0) { return; }\n");
            emit_wgsl_micro_ops(&mut s, &region.ops, "\t", "idx", "idx", true);
        }
        FusedRegionKind::Elementwise2D { .. } => {
            s.push_str("\tlet r = wid.x;\n\tif (r >= dims.d0) { return; }\n\tlet base = r * dims.d1;\n");
            let _ = writeln!(s, "\tfor (var c: u32 = lid.x; c < dims.d1; c = c + {wg}u) {{");
            s.push_str("\t\tlet idx = base + c;\n");
            emit_wgsl_micro_ops(&mut s, &region.ops, "\t\t", "idx", "c", true);
            s.push_str("\t}\n");
        }
        FusedRegionKind::RowRmsNormFused { .. } => {
            let (pre, barrier, post) = region.split_rms_barrier().ok_or(
                ComputeError::InvalidArgument("RowRmsNormFused missing barrier"),
            )?;
            let FusedMicroOp::RowRmsRstd {
                dst: rstd_reg,
                x: rms_in,
                eps_bits,
            } = barrier
            else {
                unreachable!()
            };
            s.push_str("\tlet r = wid.x;\n\tif (r >= dims.d0) { return; }\n\tlet base = r * dims.d1;\n\tvar ss: f32 = 0.0f;\n");
            let _ = writeln!(s, "\tfor (var c: u32 = lid.x; c < dims.d1; c = c + {wg}u) {{");
            s.push_str("\t\tlet idx = base + c;\n");
            emit_wgsl_micro_ops(&mut s, pre, "\t\t", "idx", "c", true);
            let _ = writeln!(s, "\t\tss = fma(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t}\n\tsmem[lid.x] = ss;\n\tworkgroupBarrier();\n");
            let _ = writeln!(
                s,
                "\tvar stride: u32 = {wg}u >> 1u;\n\twhile (stride > 0u) {{\n\t\tif (lid.x < stride) {{ smem[lid.x] = smem[lid.x] + smem[lid.x + stride]; }}\n\t\tworkgroupBarrier();\n\t\tstride = stride >> 1u;\n\t}}"
            );
            let _ = writeln!(
                s,
                "\tlet _rstd = inverseSqrt(smem[0] / f32(dims.d1) + {});",
                f32_lit(eps_bits)
            );
            let _ = writeln!(s, "\tfor (var c: u32 = lid.x; c < dims.d1; c = c + {wg}u) {{");
            s.push_str("\t\tlet idx = base + c;\n");
            emit_wgsl_micro_ops(&mut s, pre, "\t\t", "idx", "c", false);
            let _ = writeln!(s, "\t\tv[{rstd_reg}] = _rstd;");
            emit_wgsl_micro_ops(&mut s, post, "\t\t", "idx", "c", true);
            s.push_str("\t}\n");
        }
    }
    s.push_str("}\n");
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::WebGpuWgsl,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::WebGpuWgsl.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

fn emit_portable_c99_source(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    let fp = region.structural_fingerprint();
    let entry = format!("synop_c99_{fp:016x}");
    let mut s = String::with_capacity(2048);
    s.push_str("#include <math.h>\n#include <stddef.h>\n#include <stdint.h>\n\n");
    // Exact match to `synop_hal::CpuJitEntryFn` C-ABI!
    let _ = writeln!(
        s,
        "void {entry}(void* const* bufs, const uint64_t* scalars, size_t begin, size_t end) {{"
    );
    s.push_str("\t(void)scalars;\n");
    for i in 0..region.external_inputs.len() {
        let _ = writeln!(s, "\tconst float* in{i} = (const float*)bufs[{i}];");
    }
    let n_in = region.external_inputs.len();
    for o in 0..region.num_outputs {
        let _ = writeln!(s, "\tfloat* out{o} = (float*)bufs[{}];", n_in + o);
    }
    let n_v = region.num_vregs.max(1);
    let _ = writeln!(s, "\tfloat v[{n_v}];");
    match region.kind {
        FusedRegionKind::Elementwise1D { .. } => {
            s.push_str("\tfor (size_t i = begin; i < end; ++i) {\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t", "i", "i", true, false, true);
            s.push_str("\t}\n");
        }
        FusedRegionKind::Elementwise2D { cols, .. } => {
            let _ = writeln!(s, "\tconst size_t cols = {cols}ULL;");
            s.push_str("\tfor (size_t r = begin; r < end; ++r) {\n\t\tsize_t base = r * cols;\n");
            s.push_str("\t\tfor (size_t c = 0; c < cols; ++c) {\n\t\t\tsize_t idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, &region.ops, "\t\t\t", "idx", "c", true, false, true);
            s.push_str("\t\t}\n\t}\n");
        }
        FusedRegionKind::RowRmsNormFused { cols, .. } => {
            let (pre, barrier, post) = region.split_rms_barrier().ok_or(
                ComputeError::InvalidArgument("RowRmsNormFused missing barrier"),
            )?;
            let FusedMicroOp::RowRmsRstd {
                dst: rstd_reg,
                x: rms_in,
                eps_bits,
            } = barrier
            else {
                unreachable!()
            };
            let _ = writeln!(s, "\tconst size_t cols = {cols}ULL;");
            s.push_str("\tfor (size_t r = begin; r < end; ++r) {\n\t\tsize_t base = r * cols;\n\t\tfloat ss = 0.0f;\n");
            s.push_str("\t\tfor (size_t c = 0; c < cols; ++c) {\n\t\t\tsize_t idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t\t", "idx", "c", true, false, true);
            let _ = writeln!(s, "\t\t\tss = fmaf(v[{rms_in}], v[{rms_in}], ss);");
            s.push_str("\t\t}\n");
            let _ = writeln!(
                s,
                "\t\tfloat _rstd = 1.0f / sqrtf(ss / (float)cols + {});",
                f32_lit(eps_bits)
            );
            s.push_str("\t\tfor (size_t c = 0; c < cols; ++c) {\n\t\t\tsize_t idx = base + c;\n");
            emit_c_family_micro_ops(&mut s, pre, "\t\t\t", "idx", "c", false, false, true);
            let _ = writeln!(s, "\t\t\tv[{rstd_reg}] = _rstd;");
            emit_c_family_micro_ops(&mut s, post, "\t\t\t", "idx", "c", true, false, true);
            s.push_str("\t\t}\n\t}\n");
        }
    }
    s.push_str("}\n");
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::PortableC99,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::PortableC99.hal_format_tag(),
        schedule,
        payload: s.into_bytes(),
    })
}

// ============================================================================
// Pure-Rust Zero-Crate SPIR-V 1.5 Binary Word Stream Emitter & Structural Verifier
// ============================================================================

const SPIRV_MAGIC: u32 = 0x0723_0203;
const SPIRV_VERSION_1_5: u32 = 0x0001_0500;
const SPIRV_SYNOP_GENERATOR_ID: u32 = 0x5359_0001;

fn spv_push(words: &mut Vec<u32>, opcode: u16, operands: &[u32]) {
    let word_count = (1 + operands.len()) as u32;
    words.push((word_count << 16) | (opcode as u32));
    words.extend_from_slice(operands);
}

fn spv_encode_str(s: &str) -> Vec<u32> {
    let mut bytes = s.as_bytes().to_vec();
    bytes.push(0); // NUL terminator
    while bytes.len() % 4 != 0 {
        bytes.push(0);
    }
    bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

/// Emits a spec-compliant SPIR-V 1.5 compute shader binary (`GLCompute`, `StorageBuffer`,
/// `GLSL.std.450`) for `Elementwise1D` regions with zero external crates!
fn emit_vulkan_spirv_binary(
    region: &FusedRegionIr,
    schedule: TileScheduleSpec,
) -> ComputeResult<EmittedKernelArtifact> {
    if !matches!(region.kind, FusedRegionKind::Elementwise1D { .. }) {
        return Err(ComputeError::InvalidArgument(
            "VulkanSpirv binary emitter currently targets Elementwise1D regions",
        ));
    }
    let fp = region.structural_fingerprint();
    let entry = format!("synop_spv_{fp:016x}");
    let mut next_id = 1u32;
    let mut alloc = || {
        let id = next_id;
        next_id += 1;
        id
    };

    // Reserve core IDs
    let id_ext_glsl = alloc();
    let id_main = alloc();
    let id_void = alloc();
    let id_fn_type = alloc();
    let id_f32 = alloc();
    let id_u32 = alloc();
    let id_u32_vec3 = alloc();
    let id_ptr_input_v3 = alloc();
    let id_gid_var = alloc();
    let id_rta_f32 = alloc(); // OpTypeRuntimeArray f32
    let id_ssbo_struct = alloc(); // OpTypeStruct { rta_f32 }
    let id_ptr_ssbo_struct = alloc(); // OpTypePointer StorageBuffer ssbo_struct
    let id_ptr_ssbo_f32 = alloc(); // OpTypePointer StorageBuffer f32
    let id_const_u32_0 = alloc();
    let id_const_f32_0 = alloc();

    let n_in = region.external_inputs.len();
    let n_out = region.num_outputs;
    let mut buf_vars = Vec::with_capacity(n_in + n_out);
    for _ in 0..(n_in + n_out) {
        buf_vars.push(alloc());
    }

    // Collect constant f32 literals used by ops.
    let mut f32_consts: Vec<(u32, u32)> = Vec::new(); // (id, bits)
    let mut f32_const_map: HashMap<u32, u32> = HashMap::new();
    let mut intern_f32 = |bits: u32, alloc_fn: &mut dyn FnMut() -> u32| -> u32 {
        if let Some(&cid) = f32_const_map.get(&bits) {
            return cid;
        }
        let cid = alloc_fn();
        f32_const_map.insert(bits, cid);
        f32_consts.push((cid, bits));
        cid
    };
    for &op in &region.ops {
        match op {
            FusedMicroOp::ConstF32 { bits, .. } => {
                intern_f32(bits, &mut alloc);
            }
            FusedMicroOp::Clamp {
                min_bits, max_bits, ..
            } => {
                intern_f32(min_bits, &mut alloc);
                intern_f32(max_bits, &mut alloc);
            }
            FusedMicroOp::Rsqrt { eps_bits, .. } => {
                intern_f32(eps_bits, &mut alloc);
            }
            _ => {}
        }
    }

    // Build function body first so we know exact `id_bound`.
    let id_entry_lbl = alloc();
    let id_gid_val = alloc();
    let id_idx = alloc();
    let mut body: Vec<u32> = Vec::new();
    spv_push(&mut body, 248, &[id_entry_lbl]); // OpLabel
    spv_push(&mut body, 61, &[id_u32_vec3, id_gid_val, id_gid_var]); // OpLoad v3u32
    spv_push(&mut body, 81, &[id_u32, id_idx, id_gid_val, 0]); // OpCompositeExtract .x

    let mut vreg_to_spv: Vec<u32> = vec![id_const_f32_0; region.num_vregs.max(1) as usize];
    for &op in &region.ops {
        match op {
            FusedMicroOp::LoadInput { dst, in_idx, .. } => {
                let ptr_id = alloc();
                let val_id = alloc();
                spv_push(
                    &mut body,
                    65,
                    &[id_ptr_ssbo_f32, ptr_id, buf_vars[in_idx as usize], id_const_u32_0, id_idx],
                ); // OpAccessChain
                spv_push(&mut body, 61, &[id_f32, val_id, ptr_id]); // OpLoad
                vreg_to_spv[dst as usize] = val_id;
            }
            FusedMicroOp::ConstF32 { dst, bits } => {
                vreg_to_spv[dst as usize] = f32_const_map[&bits];
            }
            FusedMicroOp::Add { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 129, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFAdd
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Sub { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 131, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFSub
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Mul { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 133, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFMul
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Div { dst, a, b } => {
                let r = alloc();
                spv_push(&mut body, 136, &[id_f32, r, vreg_to_spv[a as usize], vreg_to_spv[b as usize]]); // OpFDiv
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Fma { dst, a, b, c } => {
                let r = alloc();
                // GLSL.std.450 Fma = 50
                spv_push(
                    &mut body,
                    12,
                    &[id_f32, r, id_ext_glsl, 50, vreg_to_spv[a as usize], vreg_to_spv[b as usize], vreg_to_spv[c as usize]],
                );
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Neg { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 127, &[id_f32, r, vreg_to_spv[x as usize]]); // OpFNegate
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Abs { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 4, vreg_to_spv[x as usize]]); // FAbs=4
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Sqrt { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 31, vreg_to_spv[x as usize]]); // Sqrt=31
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Rsqrt { dst, x, eps_bits } => {
                let sum = alloc();
                let r = alloc();
                spv_push(&mut body, 129, &[id_f32, sum, vreg_to_spv[x as usize], f32_const_map[&eps_bits]]);
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 32, sum]); // InverseSqrt=32
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Exp { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 27, vreg_to_spv[x as usize]]); // Exp=27
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Tanh { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 21, vreg_to_spv[x as usize]]); // Tanh=21
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Relu { dst, x } => {
                let r = alloc();
                spv_push(&mut body, 12, &[id_f32, r, id_ext_glsl, 40, vreg_to_spv[x as usize], id_const_f32_0]); // FMax=40
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::Clamp {
                dst,
                x,
                min_bits,
                max_bits,
            } => {
                let r = alloc();
                spv_push(
                    &mut body,
                    12,
                    &[id_f32, r, id_ext_glsl, 43, vreg_to_spv[x as usize], f32_const_map[&min_bits], f32_const_map[&max_bits]],
                ); // FClamp=43
                vreg_to_spv[dst as usize] = r;
            }
            FusedMicroOp::StoreOutput { out_idx, src } => {
                let ptr_id = alloc();
                spv_push(
                    &mut body,
                    65,
                    &[id_ptr_ssbo_f32, ptr_id, buf_vars[n_in + out_idx as usize], id_const_u32_0, id_idx],
                );
                spv_push(&mut body, 62, &[ptr_id, vreg_to_spv[src as usize]]); // OpStore
            }
            _ => {
                return Err(ComputeError::InvalidArgument(
                    "VulkanSpirv emitter supports algebraic/exp/tanh/relu/clamp/rsqrt ops",
                ));
            }
        }
    }
    spv_push(&mut body, 253, &[]); // OpReturn
    spv_push(&mut body, 56, &[]); // OpFunctionEnd

    // Assemble complete SPIR-V module header + sections.
    let mut words: Vec<u32> = Vec::with_capacity(128 + body.len());
    words.push(SPIRV_MAGIC);
    words.push(SPIRV_VERSION_1_5);
    words.push(SPIRV_SYNOP_GENERATOR_ID);
    words.push(next_id); // ID bound
    words.push(0); // reserved schema

    // 1. Capabilities & ExtInstImport & MemoryModel
    spv_push(&mut words, 17, &[1]); // OpCapability Shader
    let mut ext_ops = vec![id_ext_glsl];
    ext_ops.extend_from_slice(&spv_encode_str("GLSL.std.450"));
    spv_push(&mut words, 11, &ext_ops); // OpExtInstImport
    spv_push(&mut words, 14, &[0, 1]); // OpMemoryModel Logical GLSL450

    // 2. EntryPoint & ExecutionMode
    let mut ep_ops = vec![5, id_main]; // ExecutionModel::GLCompute = 5
    ep_ops.extend_from_slice(&spv_encode_str(&entry));
    ep_ops.push(id_gid_var);
    for &bv in &buf_vars {
        ep_ops.push(bv);
    }
    spv_push(&mut words, 15, &ep_ops); // OpEntryPoint
    spv_push(&mut words, 16, &[id_main, 17, schedule.block_threads.max(1), 1, 1]); // OpExecutionMode LocalSize

    // 3. Decorations
    spv_push(&mut words, 71, &[id_gid_var, 11, 28]); // BuiltIn GlobalInvocationId (28)
    spv_push(&mut words, 71, &[id_rta_f32, 6, 4]); // ArrayStride 4
    spv_push(&mut words, 71, &[id_ssbo_struct, 2]); // Block
    spv_push(&mut words, 72, &[id_ssbo_struct, 0, 35, 0]); // MemberDecorate Offset 0
    for (binding, &bv) in buf_vars.iter().enumerate() {
        spv_push(&mut words, 71, &[bv, 34, 0]); // DescriptorSet 0
        spv_push(&mut words, 71, &[bv, 33, binding as u32]); // Binding
    }

    // 4. Types, Constants & Global Variables
    spv_push(&mut words, 19, &[id_void]); // OpTypeVoid
    spv_push(&mut words, 33, &[id_fn_type, id_void]); // OpTypeFunction
    spv_push(&mut words, 22, &[id_f32, 32]); // OpTypeFloat 32
    spv_push(&mut words, 21, &[id_u32, 32, 0]); // OpTypeInt 32 0
    spv_push(&mut words, 23, &[id_u32_vec3, id_u32, 3]); // OpTypeVector u32 3
    spv_push(&mut words, 32, &[id_ptr_input_v3, 1, id_u32_vec3]); // Input=1
    spv_push(&mut words, 29, &[id_rta_f32, id_f32]); // OpTypeRuntimeArray
    spv_push(&mut words, 30, &[id_ssbo_struct, id_rta_f32]); // OpTypeStruct
    spv_push(&mut words, 32, &[id_ptr_ssbo_struct, 12, id_ssbo_struct]); // StorageBuffer=12
    spv_push(&mut words, 32, &[id_ptr_ssbo_f32, 12, id_f32]); // StorageBuffer=12

    spv_push(&mut words, 43, &[id_u32, id_const_u32_0, 0]); // OpConstant u32 0
    spv_push(&mut words, 43, &[id_f32, id_const_f32_0, 0]); // OpConstant f32 0.0
    for (cid, bits) in f32_consts {
        spv_push(&mut words, 43, &[id_f32, cid, bits]);
    }
    spv_push(&mut words, 59, &[id_ptr_input_v3, id_gid_var, 1]); // OpVariable Input
    for &bv in &buf_vars {
        spv_push(&mut words, 59, &[id_ptr_ssbo_struct, bv, 12]); // OpVariable StorageBuffer
    }

    // 5. Function Definition
    spv_push(&mut words, 54, &[id_void, id_main, 0, id_fn_type]); // OpFunction
    words.extend_from_slice(&body);

    let mut payload = Vec::with_capacity(words.len() * 4);
    for w in &words {
        payload.extend_from_slice(&w.to_le_bytes());
    }
    Ok(EmittedKernelArtifact {
        target: CodegenTarget::VulkanSpirv,
        entry_point: entry,
        fingerprint: fp,
        hal_format_tag: CodegenTarget::VulkanSpirv.hal_format_tag(),
        schedule,
        payload,
    })
}

/// Validates structural integrity of an emitted SPIR-V binary (magic, version, ID bound,
/// instruction stream word boundaries, `OpEntryPoint`, `OpFunction`..`OpFunctionEnd`).
pub fn verify_spirv_binary(bytes: &[u8]) -> ComputeResult<usize> {
    if bytes.len() < 20 || bytes.len() % 4 != 0 {
        return Err(ComputeError::InvalidArgument("SPIR-V binary invalid length"));
    }
    let words: Vec<u32> = bytes
        .chunks_exact(4)
        .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    if words[0] != SPIRV_MAGIC {
        return Err(ComputeError::InvalidArgument("SPIR-V magic mismatch"));
    }
    let id_bound = words[3];
    if id_bound < 2 {
        return Err(ComputeError::InvalidArgument("SPIR-V ID bound invalid"));
    }
    let mut pos = 5usize;
    let mut insn_count = 0usize;
    let mut has_entry = false;
    let mut has_fn = false;
    let mut has_fn_end = false;
    while pos < words.len() {
        let head = words[pos];
        let wc = (head >> 16) as usize;
        let op = (head & 0xFFFF) as u16;
        if wc == 0 || pos + wc > words.len() {
            return Err(ComputeError::InvalidArgument(
                "SPIR-V instruction truncated or zero word-count",
            ));
        }
        if op == 15 {
            has_entry = true;
        } else if op == 54 {
            has_fn = true;
        } else if op == 56 {
            has_fn_end = true;
        }
        pos += wc;
        insn_count += 1;
    }
    if !(has_entry && has_fn && has_fn_end) {
        return Err(ComputeError::InvalidArgument(
            "SPIR-V missing EntryPoint or Function/FunctionEnd",
        ));
    }
    Ok(insn_count)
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
