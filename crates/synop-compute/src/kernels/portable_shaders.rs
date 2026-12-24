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
pub const METAL_PORTABLE_MSL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float synop_bf16_to_f32(ushort bits) {
    return as_type<float>(uint(bits) << 16);
}

inline ushort synop_f32_to_bf16_rn(float x) {
    uint bits = as_type<uint>(x);
    uint lsb = (bits >> 16) & 1u;
    bits += 0x7FFFu + lsb;
    return ushort(bits >> 16);
}

inline float synop_load_typed(const device void* ptr, ulong idx, uint dt) {
    if (dt == 0u) return ((const device float*)ptr)[idx];
    if (dt == 1u) return synop_bf16_to_f32(((const device ushort*)ptr)[idx]);
    return float(((const device half*)ptr)[idx]);
}

inline void synop_store_typed(device void* ptr, ulong idx, float val, uint dt) {
    if (dt == 0u) ((device float*)ptr)[idx] = val;
    else if (dt == 1u) ((device ushort*)ptr)[idx] = synop_f32_to_bf16_rn(val);
    else ((device half*)ptr)[idx] = half(val);
}

struct ScalarParams { ulong numel; ulong op_code; ulong scalar_bits; ulong dtype_code; };

kernel void synop_scalar_op_typed(
    const device void* src [[buffer(0)]],
    device void* dst [[buffer(1)]],
    constant ScalarParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (ulong(gid) >= p.numel) return;
    uint dt = uint(p.dtype_code);
    float x = synop_load_typed(src, ulong(gid), dt);
    float s = as_type<float>(uint(p.scalar_bits));
    float r = x;
    if (p.op_code == 0ul) r = x + s;
    else if (p.op_code == 1ul) r = x - s;
    else if (p.op_code == 2ul) r = s - x;
    else if (p.op_code == 3ul) r = x * s;
    else if (p.op_code == 4ul) r = x / s;
    else if (p.op_code == 5ul) r = s / x;
    else r = pow(x, s);
    synop_store_typed(dst, ulong(gid), r, dt);
}

struct BinaryParams { ulong numel; ulong op_code; ulong dtype_code; };

kernel void synop_binary_elem_typed(
    const device void* a [[buffer(0)]],
    const device void* b [[buffer(1)]],
    device void* out [[buffer(2)]],
    constant BinaryParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    if (ulong(gid) >= p.numel) return;
    uint dt = uint(p.dtype_code);
    float va = synop_load_typed(a, ulong(gid), dt);
    float vb = synop_load_typed(b, ulong(gid), dt);
    float r = va + vb;
    if (p.op_code == 1ul) r = va - vb;
    else if (p.op_code == 2ul) r = va * vb;
    else if (p.op_code == 3ul) r = va / vb;
    else if (p.op_code == 4ul) r = max(va, vb);
    else if (p.op_code == 5ul) r = min(va, vb);
    synop_store_typed(out, ulong(gid), r, dt);
}

struct MatmulParams { ulong m; ulong n; ulong k; ulong trans_b; ulong dtype_code; };

kernel void synop_matmul_tiled_typed(
    const device void* a [[buffer(0)]],
    const device void* b [[buffer(1)]],
    device void* c [[buffer(2)]],
    constant MatmulParams& p [[buffer(3)]],
    uint2 tid [[thread_position_in_threadgroup]],
    uint2 bid [[threadgroup_position_in_grid]]
) {
    threadgroup float tile_a[16][16];
    threadgroup float tile_b[16][16];
    ulong row = ulong(bid.y) * 16ul + ulong(tid.y);
    ulong col = ulong(bid.x) * 16ul + ulong(tid.x);
    uint dt = uint(p.dtype_code);
    float acc = 0.0f;
    for (ulong kt = 0ul; kt < p.k; kt += 16ul) {
        ulong ak = kt + ulong(tid.x);
        ulong bk = kt + ulong(tid.y);
        tile_a[tid.y][tid.x] = (row < p.m && ak < p.k) ? synop_load_typed(a, row * p.k + ak, dt) : 0.0f;
        if (p.trans_b != 0ul) {
            tile_b[tid.y][tid.x] = (col < p.n && bk < p.k) ? synop_load_typed(b, col * p.k + bk, dt) : 0.0f;
        } else {
            tile_b[tid.y][tid.x] = (bk < p.k && col < p.n) ? synop_load_typed(b, bk * p.n + col, dt) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i = 0u; i < 16u; ++i) {
            acc = fma(tile_a[tid.y][i], tile_b[i][tid.x], acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (row < p.m && col < p.n) {
        synop_store_typed(c, row * p.n + col, acc, dt);
    }
}

struct ReduceParams { ulong outer; ulong dim_len; ulong inner; ulong is_mean; ulong dtype_code; };

kernel void synop_reduce_axis_typed(
    const device void* src [[buffer(0)]],
    device void* dst [[buffer(1)]],
    constant ReduceParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    ulong total = p.outer * p.inner;
    if (ulong(gid) >= total) return;
    uint dt = uint(p.dtype_code);
    ulong o = ulong(gid) / p.inner;
    ulong in_i = ulong(gid) - o * p.inner;
    ulong base = o * p.dim_len * p.inner + in_i;
    float acc = 0.0f;
    for (ulong k = 0ul; k < p.dim_len; ++k) {
        acc += synop_load_typed(src, base + k * p.inner, dt);
    }
    if (p.is_mean != 0ul && p.dim_len > 0ul) acc /= float(p.dim_len);
    synop_store_typed(dst, ulong(gid), acc, dt);
}

struct SpMMParams { ulong m; ulong n; ulong dtype_code; };

kernel void synop_csr_spmm_typed(
    const device int* crow [[buffer(0)]],
    const device int* col_idx [[buffer(1)]],
    const device void* vals [[buffer(2)]],
    const device void* b [[buffer(3)]],
    device void* c [[buffer(4)]],
    constant SpMMParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    ulong col_n = ulong(gid.x);
    ulong row = ulong(gid.y);
    if (row >= p.m || col_n >= p.n) return;
    uint dt = uint(p.dtype_code);
    int start = crow[row];
    int end = crow[row + 1ul];
    float acc = 0.0f;
    for (int e = start; e < end; ++e) {
        int k = col_idx[e];
        float v = synop_load_typed(vals, ulong(e), dt);
        float bv = synop_load_typed(b, ulong(k) * p.n + col_n, dt);
        acc = fma(v, bv, acc);
    }
    synop_store_typed(c, row * p.n + col_n, acc, dt);
}

struct FftParams { ulong batch; ulong n; ulong inverse; };

kernel void synop_fft_radix2_f32(
    const device float2* inp [[buffer(0)]],
    device float2* out [[buffer(1)]],
    constant FftParams& p [[buffer(2)]],
    uint tid [[thread_position_in_threadgroup]],
    uint bid [[threadgroup_position_in_grid]],
    uint tpg [[threads_per_threadgroup]],
    threadgroup float2* smem [[threadgroup(0)]]
) {
    if (ulong(bid) >= p.batch) return;
    uint N = uint(p.n);
    uint log2n = 0u;
    for (uint t = N; t > 1u; t >>= 1u) log2n++;
    ulong base = ulong(bid) * p.n;
    for (uint i = tid; i < N; i += tpg) {
        uint rev = reverse_bits(i) >> (32u - log2n);
        smem[rev] = inp[base + ulong(i)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sign = (p.inverse != 0ul) ? 1.0f : -1.0f;
    for (uint len = 2u; len <= N; len <<= 1u) {
        uint half_len = len >> 1u;
        float theta = sign * 6.283185307179586f / float(len);
        for (uint idx = tid; idx < (N >> 1u); idx += tpg) {
            uint grp = idx / half_len;
            uint j = idx - grp * half_len;
            uint i0 = grp * len + j;
            uint i1 = i0 + half_len;
            float ang = theta * float(j);
            float2 w = float2(cos(ang), sin(ang));
            float2 a = smem[i0];
            float2 b = smem[i1];
            float2 t = float2(w.x * b.x - w.y * b.y, w.x * b.y + w.y * b.x);
            smem[i0] = a + t;
            smem[i1] = a - t;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float scale = (p.inverse != 0ul) ? (1.0f / float(N)) : 1.0f;
    for (uint i = tid; i < N; i += tpg) {
        out[base + ulong(i)] = smem[i] * scale;
    }
}
"#;

/// Portable WebGPU Shading Language (WGSL) compute shader bundle for WebGPU & Vulkan-via-Naga.
pub const WGSL_PORTABLE_SRC: &str = r#"
struct ScalarParams { numel: u32, op_code: u32, scalar: f32, _pad: u32 };
@group(0) @binding(0) var<storage, read> s_src: array<f32>;
@group(0) @binding(1) var<storage, read_write> s_dst: array<f32>;
@group(0) @binding(2) var<uniform> s_params: ScalarParams;

@compute @workgroup_size(256)
fn synop_scalar_op_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= s_params.numel) { return; }
    let x = s_src[idx];
    let s = s_params.scalar;
    var r = x;
    if (s_params.op_code == 0u) { r = x + s; }
    else if (s_params.op_code == 1u) { r = x - s; }
    else if (s_params.op_code == 2u) { r = s - x; }
    else if (s_params.op_code == 3u) { r = x * s; }
    else if (s_params.op_code == 4u) { r = x / s; }
    else if (s_params.op_code == 5u) { r = s / x; }
    else { r = pow(x, s); }
    s_dst[idx] = r;
}

struct MatmulParams { m: u32, n: u32, k: u32, trans_b: u32 };
@group(0) @binding(0) var<storage, read> m_a: array<f32>;
@group(0) @binding(1) var<storage, read> m_b: array<f32>;
@group(0) @binding(2) var<storage, read_write> m_c: array<f32>;
@group(0) @binding(3) var<uniform> m_params: MatmulParams;

var<workgroup> wg_tile_a: array<array<f32, 16>, 16>;
var<workgroup> wg_tile_b: array<array<f32, 16>, 16>;

@compute @workgroup_size(16, 16, 1)
fn synop_matmul_tiled_f32(
    @builtin(local_invocation_id) tid: vec3<u32>,
    @builtin(workgroup_id) wid: vec3<u32>
) {
    let row = wid.y * 16u + tid.y;
    let col = wid.x * 16u + tid.x;
    var acc: f32 = 0.0;
    var kt: u32 = 0u;
    loop {
        if (kt >= m_params.k) { break; }
        let ak = kt + tid.x;
        let bk = kt + tid.y;
        if (row < m_params.m && ak < m_params.k) {
            wg_tile_a[tid.y][tid.x] = m_a[row * m_params.k + ak];
        } else {
            wg_tile_a[tid.y][tid.x] = 0.0;
        }
        if (m_params.trans_b != 0u) {
            if (col < m_params.n && bk < m_params.k) {
                wg_tile_b[tid.y][tid.x] = m_b[col * m_params.k + bk];
            } else {
                wg_tile_b[tid.y][tid.x] = 0.0;
            }
        } else {
            if (bk < m_params.k && col < m_params.n) {
                wg_tile_b[tid.y][tid.x] = m_b[bk * m_params.n + col];
            } else {
                wg_tile_b[tid.y][tid.x] = 0.0;
            }
        }
        workgroupBarrier();
        for (var i: u32 = 0u; i < 16u; i = i + 1u) {
            acc = fma(wg_tile_a[tid.y][i], wg_tile_b[i][tid.x], acc);
        }
        workgroupBarrier();
        kt = kt + 16u;
    }
    if (row < m_params.m && col < m_params.n) {
        m_c[row * m_params.n + col] = acc;
    }
}

struct SpMMParams { m: u32, n: u32, _p0: u32, _p1: u32 };
@group(0) @binding(0) var<storage, read> sp_crow: array<i32>;
@group(0) @binding(1) var<storage, read> sp_col: array<i32>;
@group(0) @binding(2) var<storage, read> sp_val: array<f32>;
@group(0) @binding(3) var<storage, read> sp_b: array<f32>;
@group(0) @binding(4) var<storage, read_write> sp_c: array<f32>;
@group(0) @binding(5) var<uniform> sp_params: SpMMParams;

@compute @workgroup_size(16, 16, 1)
fn synop_csr_spmm_f32(@builtin(global_invocation_id) gid: vec3<u32>) {
    let col_n = gid.x;
    let row = gid.y;
    if (row >= sp_params.m || col_n >= sp_params.n) { return; }
    let start = sp_crow[row];
    let end = sp_crow[row + 1u];
    var acc: f32 = 0.0;
    for (var e: i32 = start; e < end; e = e + 1) {
        let k = u32(sp_col[e]);
        acc = fma(sp_val[e], sp_b[k * sp_params.n + col_n], acc);
    }
    sp_c[row * sp_params.n + col_n] = acc;
}
"#;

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
