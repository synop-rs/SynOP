//! Native CUDA Sparse Matrix-Matrix Multiplication (CSR & COO SpMM) kernels
//! with native `F32`, `BF16`, and `F16` support (FP32 accumulation, zero F32-cast scratch).
//!
//! Uses a warp-cooperative row-broadcast CSR SpMM kernel (`__shfl_sync` over `col_idx`/`val`)
//! for 100% coalesced 128-byte reads on dense RHS `B` and coalesced writes on output `C`.

use std::sync::OnceLock;

use synop_dtype::ScalarDType;
use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const SPARSE_CUDA_BODY: &str = r#"
extern "C" {

// Vectorized 4-col-per-lane warp-cooperative CSR SpMM for F32 (N % 4 == 0):
// Each lane loads float4 (16B) -> 128 cols per warp, 4x fewer CSR index broadcasts!
__global__ void synop_csr_spmm_f32_vec4(
    const int* __restrict__ crow,
    const int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float4* __restrict__ b_f4,
    float4* __restrict__ c_f4,
    unsigned long long m_u64,
    unsigned long long n4_u64
) {
    unsigned int M = (unsigned int)m_u64;
    unsigned int N4 = (unsigned int)n4_u64;
    unsigned int lane = threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;
    unsigned int col4 = blockIdx.x * 32u + lane;

    int row_start = crow[row];
    int row_end = crow[row + 1];

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int base = row_start; base < row_end; base += 32) {
        int p = base + (int)lane;
        int c_i = (p < row_end) ? col_idx[p] : 0;
        float v_i = (p < row_end) ? vals[p] : 0.0f;
        int limit = row_end - base;
        if (limit > 32) limit = 32;

        #pragma unroll 4
        for (int k = 0; k < limit; ++k) {
            int k_col = __shfl_sync(0xFFFFFFFFu, c_i, k);
            float k_val = __shfl_sync(0xFFFFFFFFu, v_i, k);
            if (col4 < N4) {
                float4 bv = b_f4[(unsigned long long)k_col * N4 + col4];
                a0 = fmaf(k_val, bv.x, a0);
                a1 = fmaf(k_val, bv.y, a1);
                a2 = fmaf(k_val, bv.z, a2);
                a3 = fmaf(k_val, bv.w, a3);
            }
        }
    }
    if (col4 < N4) {
        c_f4[(unsigned long long)row * N4 + col4] = make_float4(a0, a1, a2, a3);
    }
}

// Vectorized 2-col-per-lane warp-cooperative CSR SpMM for BF16/F16 (N % 2 == 0):
// Each lane loads 32-bit packed pair (2x bf16 or 2x f16) -> 128B coalesced per warp, 2x bandwidth!
__global__ void synop_csr_spmm_half2(
    const int* __restrict__ crow,
    const int* __restrict__ col_idx,
    const unsigned short* __restrict__ vals,
    const unsigned int* __restrict__ b_u32,
    unsigned int* __restrict__ c_u32,
    unsigned long long m_u64,
    unsigned long long n_pairs_u64,
    unsigned long long is_f16_u64
) {
    unsigned int M = (unsigned int)m_u64;
    unsigned int N2 = (unsigned int)n_pairs_u64;
    unsigned int lane = threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;
    unsigned int col2 = blockIdx.x * 32u + lane;
    int is_f16 = (int)is_f16_u64;

    int row_start = crow[row];
    int row_end = crow[row + 1];

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int base = row_start; base < row_end; base += 32) {
        int p = base + (int)lane;
        int c_i = (p < row_end) ? col_idx[p] : 0;
        float v_i = 0.0f;
        if (p < row_end) {
            unsigned short raw = vals[p];
            v_i = is_f16 ? synop_f16_to_f32(raw) : synop_bf16_to_f32(raw);
        }
        int limit = row_end - base;
        if (limit > 32) limit = 32;

        #pragma unroll 4
        for (int k = 0; k < limit; ++k) {
            int k_col = __shfl_sync(0xFFFFFFFFu, c_i, k);
            float k_val = __shfl_sync(0xFFFFFFFFu, v_i, k);
            if (col2 < N2) {
                unsigned int packed = b_u32[(unsigned long long)k_col * N2 + col2];
                unsigned short h0 = (unsigned short)(packed & 0xFFFFu);
                unsigned short h1 = (unsigned short)(packed >> 16);
                float b0 = is_f16 ? synop_f16_to_f32(h0) : synop_bf16_to_f32(h0);
                float b1 = is_f16 ? synop_f16_to_f32(h1) : synop_bf16_to_f32(h1);
                acc0 = fmaf(k_val, b0, acc0);
                acc1 = fmaf(k_val, b1, acc1);
            }
        }
    }
    if (col2 < N2) {
        unsigned short o0 = is_f16 ? synop_f32_to_f16_rn(acc0) : synop_f32_to_bf16_rn(acc0);
        unsigned short o1 = is_f16 ? synop_f32_to_f16_rn(acc1) : synop_f32_to_bf16_rn(acc1);
        c_u32[(unsigned long long)row * N2 + col2] = ((unsigned int)o0) | (((unsigned int)o1) << 16);
    }
}

// Warp-cooperative typed CSR SpMM: C[M, N] = A_csr[M, K] @ B[K, N]
// dtype_code: 0 = F32, 1 = BF16, 2 = F16, 3 = FP8_E4M3FN (FP32 accumulation)
__global__ void synop_csr_spmm_typed(
    const int* __restrict__ crow,
    const int* __restrict__ col_idx,
    const void* __restrict__ vals,
    const void* __restrict__ b,
    void* __restrict__ c,
    unsigned long long m_u64,
    unsigned long long n_u64,
    unsigned long long dtype_code_u64
) {
    unsigned int M = (unsigned int)m_u64;
    unsigned int N = (unsigned int)n_u64;
    unsigned int dt = (unsigned int)dtype_code_u64;
    unsigned int lane = threadIdx.x;
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;
    unsigned int col_n = blockIdx.x * 32u + lane;

    int row_start = crow[row];
    int row_end = crow[row + 1];

    float acc = 0.0f;
    for (int base = row_start; base < row_end; base += 32) {
        int p = base + (int)lane;
        int c_i = (p < row_end) ? col_idx[p] : 0;
        float v_i = (p < row_end) ? synop_load_typed(vals, (unsigned long long)p, dt) : 0.0f;
        int limit = row_end - base;
        if (limit > 32) limit = 32;

        #pragma unroll 4
        for (int k = 0; k < limit; ++k) {
            int k_col = __shfl_sync(0xFFFFFFFFu, c_i, k);
            float k_val = __shfl_sync(0xFFFFFFFFu, v_i, k);
            if (col_n < N) {
                float bv = synop_load_typed(b, (unsigned long long)k_col * N + col_n, dt);
                acc = fmaf(k_val, bv, acc);
            }
        }
    }
    if (col_n < N) {
        synop_store_typed(c, (unsigned long long)row * N + col_n, acc, dt);
    }
}

// COO SpMM: C[M, N] = A_coo[M, K] @ B[K, N] (F32 atomic accumulation; vals/b natively F32/BF16/F16)
__global__ void synop_coo_spmm_typed_to_f32(
    const int* __restrict__ row_idx,
    const int* __restrict__ col_idx,
    const void* __restrict__ vals,
    const void* __restrict__ b,
    float* __restrict__ c_f32,
    unsigned long long nnz_u64,
    unsigned long long n_u64,
    unsigned long long dtype_code_u64
) {
    unsigned int nnz = (unsigned int)nnz_u64;
    unsigned int N = (unsigned int)n_u64;
    unsigned int dt = (unsigned int)dtype_code_u64;
    unsigned int e = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col_n = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz || col_n >= N) return;

    int r = row_idx[e];
    int k = col_idx[e];
    float v = synop_load_typed(vals, (unsigned long long)e, dt);
    float bv = synop_load_typed(b, (unsigned long long)k * N + col_n, dt);
    atomicAdd(&c_f32[(unsigned long long)r * N + col_n], v * bv);
}

}
"#;

fn sparse_cuda_src() -> &'static str {
    static SRC: OnceLock<String> = OnceLock::new();
    SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{SPARSE_CUDA_BODY}"))
}

fn compile_sparse_fn(ctx: &ComputeContext, name: &'static str) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(name, name, KernelSpec::FMT_CUDA_NVRTC_SRC, sparse_cuda_src().as_bytes())
}

#[inline]
pub fn dtype_code_f32_bf16_f16(dt: ScalarDType) -> Option<u64> {
    match dt {
        ScalarDType::F32 => Some(0),
        ScalarDType::BF16 => Some(1),
        ScalarDType::F16 => Some(2),
        ScalarDType::F8E4M3FN => Some(3),
        _ => None,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_csr_spmm_typed(
    ctx: &ComputeContext,
    crow: &DenseTensor,
    col_idx: &DenseTensor,
    vals: &DenseTensor,
    rhs: &DenseTensor,
    out: &DenseTensor,
    m: usize,
    n: usize,
) -> ComputeResult<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    let dt_code = dtype_code_f32_bf16_f16(rhs.dtype())
        .ok_or(ComputeError::InvalidArgument("cuda_csr_spmm_typed: expected F32, BF16, F16, or F8E4M3FN"))?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        crow.buffer(),
        col_idx.buffer(),
        vals.buffer(),
        rhs.buffer(),
        out.buffer(),
    ];
    if dt_code == 0 && n % 4 == 0 {
        let n4 = n / 4;
        let kern = compile_sparse_fn(ctx, "synop_csr_spmm_f32_vec4")?;
        let mut grid = LaunchGrid::new_1d(1, 1);
        grid.grid = [n4.div_ceil(32) as u32, m.div_ceil(4) as u32, 1];
        grid.block = [32, 4, 1];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &[m as u64, n4 as u64]),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    if (dt_code == 1 || dt_code == 2) && n % 2 == 0 {
        let n2 = n / 2;
        let kern = compile_sparse_fn(ctx, "synop_csr_spmm_half2")?;
        let mut grid = LaunchGrid::new_1d(1, 1);
        grid.grid = [n2.div_ceil(32) as u32, m.div_ceil(4) as u32, 1];
        grid.block = [32, 4, 1];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &[m as u64, n2 as u64, u64::from(dt_code == 2)]),
            &ctx.exec_ctx(),
        )?;
        return Ok(());
    }
    let kern = compile_sparse_fn(ctx, "synop_csr_spmm_typed")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [n.div_ceil(32) as u32, m.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[m as u64, n as u64, dt_code]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_coo_spmm_typed_to_f32(
    ctx: &ComputeContext,
    row_idx: &DenseTensor,
    col_idx: &DenseTensor,
    vals: &DenseTensor,
    rhs: &DenseTensor,
    out_f32: &DenseTensor,
    nnz: usize,
    n: usize,
) -> ComputeResult<()> {
    if nnz == 0 || n == 0 {
        return Ok(());
    }
    let dt_code = dtype_code_f32_bf16_f16(rhs.dtype())
        .ok_or(ComputeError::InvalidArgument("cuda_coo_spmm_typed: expected F32, BF16, or F16"))?;
    let kern = compile_sparse_fn(ctx, "synop_coo_spmm_typed_to_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        row_idx.buffer(),
        col_idx.buffer(),
        vals.buffer(),
        rhs.buffer(),
        out_f32.buffer(),
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [n.div_ceil(32) as u32, nnz.div_ceil(8) as u32, 1];
    grid.block = [32, 8, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[nnz as u64, n as u64, dt_code]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
