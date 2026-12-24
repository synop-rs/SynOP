//! Portable Multi-Vendor GPU Shader Layer (`CUDA NVRTC` / `AMD ROCm HIPRTC` / `Apple Metal MSL 3.0` / `WebGPU WGSL`).
//!
//! Eliminates NVIDIA-only lock-in across SynOP's compute kernels:
//! - **CUDA -> ROCm (HIP) single-source transpiler** (`cuda_to_hip_source`): translates standard CUDA
//!   kernels + warp intrinsics (`__shfl_sync`, `__shfl_down_sync`, `__shfl_xor_sync`) into valid
//!   HIPRTC C++ for AMD CDNA/RDNA GPUs without maintaining duplicate kernel files.
//! - **Apple Metal MSL 3.0 native shader bundle** (`METAL_PORTABLE_MSL_SRC`): native `float` / `bfloat16` /
//!   `half` kernels with `threadgroup` tiling & `simd_broadcast` cooperative SpMM.
//! - **WebGPU / Vulkan Compute WGSL bundle** (`WGSL_PORTABLE_SRC`): portable `@compute @workgroup_size`
//!   kernels for browser/Vulkan/WebGPU targets.

use std::sync::Arc;

use synop_hal::{CompiledKernel, DeviceKind, KernelSpec};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult};

/// Portable GPU shader target corresponding to [`synop_hal::DeviceKind`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PortableShaderTarget {
    CudaNvrtc,
    RocmHiprtc,
    MetalMsl,
    WebGpuWgsl,
}

impl PortableShaderTarget {
    pub fn from_device_kind(kind: DeviceKind) -> Option<Self> {
        match kind {
            DeviceKind::CUDA => Some(Self::CudaNvrtc),
            DeviceKind::ROCM => Some(Self::RocmHiprtc),
            DeviceKind::METAL => Some(Self::MetalMsl),
            DeviceKind::WEBGPU => Some(Self::WebGpuWgsl),
            _ => None,
        }
    }

    pub const fn kernel_format_tag(self) -> u8 {
        match self {
            Self::CudaNvrtc => KernelSpec::FMT_CUDA_NVRTC_SRC,
            Self::RocmHiprtc => KernelSpec::FMT_ROCM_HIPRTC_SRC,
            Self::MetalMsl => KernelSpec::FMT_METAL_MSL,
            Self::WebGpuWgsl => KernelSpec::FMT_WEBGPU_WGSL,
        }
    }
}

/// Strips the leading warp mask argument from CUDA `*_sync(mask, ...)` calls to produce
/// portable AMD ROCm HIP wavefront intrinsics (`__shfl`, `__shfl_down`, `__shfl_xor`).
fn strip_sync_mask(src: &str, cuda_fn: &str, hip_fn: &str) -> String {
    let mut out = String::with_capacity(src.len() + 64);
    let mut rest = src;
    while let Some(pos) = rest.find(cuda_fn) {
        out.push_str(&rest[..pos]);
        let after_name = &rest[pos + cuda_fn.len()..];
        if let Some(open_paren) = after_name.find('(') {
            if after_name[..open_paren].trim().is_empty() {
                let inside = &after_name[open_paren + 1..];
                if let Some(comma) = inside.find(',') {
                    out.push_str(hip_fn);
                    out.push('(');
                    rest = inside[comma + 1..].trim_start();
                    continue;
                }
            }
        }
        out.push_str(cuda_fn);
        rest = after_name;
    }
    out.push_str(rest);
    out
}

/// Translates a portable CUDA NVRTC kernel source into an AMD ROCm HIPRTC C++ source.
///
/// Handles:
/// - `<hip/hip_runtime.h>` header injection
/// - `__shfl_sync` / `__shfl_down_sync` / `__shfl_xor_sync` -> HIP `__shfl*`
/// - `__syncwarp()` -> `__threadfence_block()`
pub fn cuda_to_hip_source(cuda_src: &str) -> String {
    let s1 = strip_sync_mask(cuda_src, "__shfl_sync", "__shfl");
    let s2 = strip_sync_mask(&s1, "__shfl_down_sync", "__shfl_down");
    let s3 = strip_sync_mask(&s2, "__shfl_xor_sync", "__shfl_xor");
    let s4 = s3.replace("__syncwarp()", "__threadfence_block()");
    format!(
        "#include <hip/hip_runtime.h>\n#ifndef __CUDA_ARCH__\n#define __CUDA_ARCH__ 0\n#endif\n{s4}"
    )
}

/// Portable Apple Metal Shading Language (MSL 3.0) compute shader bundle.
/// Supports `F32`, `BF16` (uint16 bit-cast), and `F16` (native `half`) on Apple Silicon UMA.
pub const METAL_PORTABLE_MSL_SRC: &str = include_str!("shaders/portable.metal");

/// Portable WebGPU Shading Language (WGSL) compute shader bundle for WebGPU & Vulkan-via-Naga.
pub const WGSL_PORTABLE_SRC: &str = include_str!("shaders/portable.wgsl");

/// Compiles a portable kernel for the active [`ComputeContext`]'s device kind:
/// - `CUDA` -> compiles `cuda_src` via NVRTC
/// - `ROCM` -> transpiles `cuda_src` via [`cuda_to_hip_source`] and compiles via HIPRTC
/// - `METAL` -> compiles [`METAL_PORTABLE_MSL_SRC`] via Metal MSL
/// - `WEBGPU` -> compiles [`WGSL_PORTABLE_SRC`] via WGSL
pub fn compile_portable_kernel(
    ctx: &ComputeContext,
    entry: &'static str,
    cuda_src: &str,
) -> ComputeResult<Arc<dyn CompiledKernel>> {
    let target = PortableShaderTarget::from_device_kind(ctx.device_kind()).ok_or(
        ComputeError::InvalidArgument("compile_portable_kernel: unsupported device kind"),
    )?;
    match target {
        PortableShaderTarget::CudaNvrtc => ctx.get_or_compile_source(
            entry,
            entry,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            cuda_src.as_bytes(),
        ),
        PortableShaderTarget::RocmHiprtc => {
            let hip = cuda_to_hip_source(cuda_src);
            ctx.get_or_compile_source(
                entry,
                entry,
                KernelSpec::FMT_ROCM_HIPRTC_SRC,
                hip.as_bytes(),
            )
        }
        PortableShaderTarget::MetalMsl => ctx.get_or_compile_source(
            entry,
            entry,
            KernelSpec::FMT_METAL_MSL,
            METAL_PORTABLE_MSL_SRC.as_bytes(),
        ),
        PortableShaderTarget::WebGpuWgsl => ctx.get_or_compile_source(
            entry,
            entry,
            KernelSpec::FMT_WEBGPU_WGSL,
            WGSL_PORTABLE_SRC.as_bytes(),
        ),
    }
}

/// Portable CUDA/HIP C++ core shader bundle (Matmul, Binary Elem, Reduce Axis) for ROCm HIPRTC.
pub const PORTABLE_CUDA_HIP_CORE_SRC: &str = r#"
extern "C" {

__global__ void synop_binary_elem_typed(
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ out,
    unsigned long long numel,
    unsigned long long op_code,
    unsigned long long dtype_code
) {
    unsigned long long i = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= numel) return;
    unsigned int dt = (unsigned int)dtype_code;
    float va = synop_load_typed(a, i, dt);
    float vb = synop_load_typed(b, i, dt);
    float r = va + vb;
    if (op_code == 1ULL) r = va - vb;
    else if (op_code == 2ULL) r = va * vb;
    else if (op_code == 3ULL) r = va / vb;
    else if (op_code == 4ULL) r = (va > vb) ? va : vb;
    else if (op_code == 5ULL) r = (va < vb) ? va : vb;
    synop_store_typed(out, i, r, dt);
}

__global__ void synop_matmul_tiled_typed(
    const void* __restrict__ a,
    const void* __restrict__ b,
    void* __restrict__ c,
    unsigned long long m,
    unsigned long long n,
    unsigned long long k,
    unsigned long long trans_b,
    unsigned long long dtype_code
) {
    __shared__ float ta[16][16];
    __shared__ float tb[16][16];
    unsigned long long row = (unsigned long long)blockIdx.y * 16ULL + threadIdx.y;
    unsigned long long col = (unsigned long long)blockIdx.x * 16ULL + threadIdx.x;
    unsigned int dt = (unsigned int)dtype_code;
    float acc = 0.0f;
    for (unsigned long long kt = 0ULL; kt < k; kt += 16ULL) {
        unsigned long long ak = kt + threadIdx.x;
        unsigned long long bk = kt + threadIdx.y;
        ta[threadIdx.y][threadIdx.x] = (row < m && ak < k) ? synop_load_typed(a, row * k + ak, dt) : 0.0f;
        if (trans_b) {
            tb[threadIdx.y][threadIdx.x] = (col < n && bk < k) ? synop_load_typed(b, col * k + bk, dt) : 0.0f;
        } else {
            tb[threadIdx.y][threadIdx.x] = (bk < k && col < n) ? synop_load_typed(b, bk * n + col, dt) : 0.0f;
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc = fmaf(ta[threadIdx.y][i], tb[i][threadIdx.x], acc);
        }
        __syncthreads();
    }
    if (row < m && col < n) {
        synop_store_typed(c, row * n + col, acc, dt);
    }
}

__global__ void synop_reduce_axis_typed(
    const void* __restrict__ src,
    void* __restrict__ dst,
    unsigned long long outer,
    unsigned long long dim_len,
    unsigned long long inner,
    unsigned long long is_mean,
    unsigned long long dtype_code
) {
    unsigned long long total = outer * inner;
    unsigned long long gid = (unsigned long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (gid >= total) return;
    unsigned int dt = (unsigned int)dtype_code;
    unsigned long long o = gid / inner;
    unsigned long long in_i = gid - o * inner;
    unsigned long long base = o * dim_len * inner + in_i;
    float acc = 0.0f;
    for (unsigned long long k = 0ULL; k < dim_len; ++k) {
        acc += synop_load_typed(src, base + k * inner, dt);
    }
    if (is_mean && dim_len > 0ULL) acc /= (float)dim_len;
    synop_store_typed(dst, gid, acc, dt);
}

}
"#;

/// Combined portable CUDA/HIP source including BF16/F16 conversion helpers.
pub fn portable_cuda_hip_core_src() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        format!(
            "{}\n{}",
            crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS,
            PORTABLE_CUDA_HIP_CORE_SRC
        )
    })
}

#[inline]
fn portable_dtype_code(dt: synop_dtype::ScalarDType) -> Option<u64> {
    match dt {
        synop_dtype::ScalarDType::F32 => Some(0),
        synop_dtype::ScalarDType::BF16 => Some(1),
        synop_dtype::ScalarDType::F16 => Some(2),
        _ => None,
    }
}

/// Attempts native portable GPU execution of same-shape elementwise binary op (`F32`/`BF16`/`F16`)
/// on `ROCm (HIPRTC)` or `Metal (MSL)`. Returns `Ok(None)` when shapes require broadcasting or
/// the device does not support native compilation, allowing clean Host-Bridge fallback.
pub fn try_portable_binary_elem(
    ctx: &ComputeContext,
    a: &crate::DenseTensor,
    b: &crate::DenseTensor,
    op_code: u64,
) -> ComputeResult<Option<crate::DenseTensor>> {
    if a.dtype() != b.dtype() || a.rank() != b.rank() || a.dims()[..a.rank()] != b.dims()[..b.rank()] {
        return Ok(None);
    }
    let Some(dt) = portable_dtype_code(a.dtype()) else {
        return Ok(None);
    };
    let ac = a.contiguous(ctx)?;
    let bc = b.contiguous(ctx)?;
    let Ok(kern) = compile_portable_kernel(ctx, "synop_binary_elem_typed", portable_cuda_hip_core_src()) else {
        return Ok(None);
    };
    let dims: Vec<i64> = ac.dims()[..ac.rank()].iter().map(|&d| d as i64).collect();
    let out = crate::DenseTensor::allocate(ctx, &dims, ac.dtype())?;
    let numel = ac.numel();
    if numel > 0 {
        let bufs: [&dyn synop_hal::DeviceBuffer; 3] = [ac.buffer(), bc.buffer(), out.buffer()];
        let scalars = [numel as u64, op_code, dt];
        let args = synop_hal::KernelArgs::new(
            synop_hal::LaunchGrid::new_1d(numel.div_ceil(256) as u32, 256),
            &bufs,
            &scalars,
        );
        ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    }
    Ok(Some(out))
}

/// Attempts native portable GPU 2D tiled MatMul (`F32`/`BF16`/`F16`) on `ROCm (HIPRTC)` or `Metal (MSL)`.
pub fn try_portable_matmul_2d(
    ctx: &ComputeContext,
    a: &crate::DenseTensor,
    b: &crate::DenseTensor,
    trans_b: bool,
) -> ComputeResult<Option<crate::DenseTensor>> {
    if a.rank() != 2 || b.rank() != 2 || a.dtype() != b.dtype() {
        return Ok(None);
    }
    let Some(dt) = portable_dtype_code(a.dtype()) else {
        return Ok(None);
    };
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (bk, n) = if trans_b { (b.dims()[1], b.dims()[0]) } else { (b.dims()[0], b.dims()[1]) };
    if k != bk {
        return Ok(None);
    }
    let ac = a.contiguous(ctx)?;
    let bc = b.contiguous(ctx)?;
    let Ok(kern) = compile_portable_kernel(ctx, "synop_matmul_tiled_typed", portable_cuda_hip_core_src()) else {
        return Ok(None);
    };
    let out = crate::DenseTensor::allocate(ctx, &[m as i64, n as i64], ac.dtype())?;
    if m > 0 && n > 0 {
        let bufs: [&dyn synop_hal::DeviceBuffer; 3] = [ac.buffer(), bc.buffer(), out.buffer()];
        let mut grid = synop_hal::LaunchGrid::new_1d(1, 1);
        grid.grid = [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1];
        grid.block = [16, 16, 1];
        let scalars = [m as u64, n as u64, k as u64, u64::from(trans_b), dt];
        let args = synop_hal::KernelArgs::new(
            grid,
            &bufs,
            &scalars,
        );
        ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    }
    Ok(Some(out))
}

/// Attempts native portable GPU axis sum/mean reduction (`F32`/`BF16`/`F16`) on `ROCm (HIPRTC)` or `Metal (MSL)`.
pub fn try_portable_reduce_axis(
    ctx: &ComputeContext,
    x: &crate::DenseTensor,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> ComputeResult<Option<crate::DenseTensor>> {
    if dim >= x.rank() {
        return Ok(None);
    }
    let Some(dt) = portable_dtype_code(x.dtype()) else {
        return Ok(None);
    };
    let xc = x.contiguous(ctx)?;
    let Ok(kern) = compile_portable_kernel(ctx, "synop_reduce_axis_typed", portable_cuda_hip_core_src()) else {
        return Ok(None);
    };
    let dims = &xc.dims()[..xc.rank()];
    let outer: usize = dims[..dim].iter().product::<usize>().max(1);
    let dim_len = dims[dim];
    let inner: usize = dims[dim + 1..].iter().product::<usize>().max(1);
    let mut out_dims: Vec<i64> = Vec::with_capacity(dims.len());
    for (i, &d) in dims.iter().enumerate() {
        if i == dim {
            if keepdim {
                out_dims.push(1);
            }
        } else {
            out_dims.push(d as i64);
        }
    }
    if out_dims.is_empty() {
        out_dims.push(1);
    }
    let out = crate::DenseTensor::allocate(ctx, &out_dims, xc.dtype())?;
    let total = outer * inner;
    if total > 0 {
        let bufs: [&dyn synop_hal::DeviceBuffer; 2] = [xc.buffer(), out.buffer()];
        let scalars = [outer as u64, dim_len as u64, inner as u64, u64::from(is_mean), dt];
        let args = synop_hal::KernelArgs::new(
            synop_hal::LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &bufs,
            &scalars,
        );
        ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cuda_to_hip_translates_warp_shuffles_cleanly() {
        let cuda = r#"
        __global__ void k(float* x) {
            int c = __shfl_sync(0xFFFFFFFFu, threadIdx.x, 0);
            float v = __shfl_down_sync(0xFFFFFFFFu, x[0], 16);
            __syncwarp();
            x[c] = v;
        }"#;
        let hip = cuda_to_hip_source(cuda);
        assert!(hip.contains("#include <hip/hip_runtime.h>"));
        assert!(hip.contains("__shfl(threadIdx.x, 0)"));
        assert!(hip.contains("__shfl_down(x[0], 16)"));
        assert!(!hip.contains("__shfl_sync"));
        assert!(!hip.contains("__shfl_down_sync"));
        assert!(hip.contains("__threadfence_block()"));
    }

    #[test]
    fn metal_and_wgsl_bundles_expose_all_core_entrypoints() {
        for entry in [
            "synop_scalar_op_typed",
            "synop_binary_elem_typed",
            "synop_matmul_tiled_typed",
            "synop_reduce_axis_typed",
            "synop_csr_spmm_typed",
            "synop_fft_radix2_f32",
        ] {
            assert!(METAL_PORTABLE_MSL_SRC.contains(entry), "missing Metal entry {entry}");
        }
        for entry in [
            "synop_scalar_op_f32",
            "synop_matmul_tiled_f32",
            "synop_csr_spmm_f32",
        ] {
            assert!(WGSL_PORTABLE_SRC.contains(entry), "missing WGSL entry {entry}");
        }
    }
}
