//! Native CUDA Sparse Matrix-Matrix Multiplication (CSR & COO SpMM) kernels.
//!
//! Uses a warp-cooperative row-broadcast CSR SpMM kernel (`__shfl_sync` over `col_idx`/`val`)
//! for 100% coalesced 128-byte reads on dense RHS `B` and coalesced writes on output `C`.

use synop_hal::{DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

const SPARSE_CUDA_SRC: &str = r#"
extern "C" {

// Warp-cooperative CSR SpMM: C[M, N] = A_csr[M, K] @ B[K, N]
// Block = (32, 4) -> 4 warps per block, each warp handles 1 row of A across a 32-col tile of N.
// Grid  = (ceil(N / 32), ceil(M / 4))
__global__ void synop_csr_spmm_f32(
    const int* __restrict__ crow,
    const int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned long long m_u64,
    unsigned long long n_u64
) {
    unsigned int M = (unsigned int)m_u64;
    unsigned int N = (unsigned int)n_u64;
    unsigned int lane = threadIdx.x; // 0..31
    unsigned int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M) return;
    unsigned int col_n = blockIdx.x * 32u + lane;

    int row_start = crow[row];
    int row_end = crow[row + 1];

    float acc = 0.0f;
    // Process 32 non-zeros per iteration, broadcasting (col, val) across the warp via shfl_sync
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
            if (col_n < N) {
                acc = fmaf(k_val, b[(unsigned long long)k_col * N + col_n], acc);
            }
        }
    }
    if (col_n < N) {
        c[(unsigned long long)row * N + col_n] = acc;
    }
}

// COO SpMM: C[M, N] = A_coo[M, K] @ B[K, N] (atomicAdd over NNZ, coalesced across N)
// Grid = (ceil(N / 32), ceil(nnz / 8)), Block = (32, 8)
__global__ void synop_coo_spmm_f32(
    const int* __restrict__ row_idx,
    const int* __restrict__ col_idx,
    const float* __restrict__ vals,
    const float* __restrict__ b,
    float* __restrict__ c,
    unsigned long long nnz_u64,
    unsigned long long n_u64
) {
    unsigned int nnz = (unsigned int)nnz_u64;
    unsigned int N = (unsigned int)n_u64;
    unsigned int e = blockIdx.y * blockDim.y + threadIdx.y;
    unsigned int col_n = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= nnz || col_n >= N) return;

    int r = row_idx[e];
    int k = col_idx[e];
    float v = vals[e];
    float prod = v * b[(unsigned long long)k * N + col_n];
    atomicAdd(&c[(unsigned long long)r * N + col_n], prod);
}

}
"#;

fn compile_sparse_fn(ctx: &ComputeContext, name: &'static str) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    ctx.get_or_compile_source(name, name, KernelSpec::FMT_CUDA_NVRTC_SRC, SPARSE_CUDA_SRC.as_bytes())
}

pub fn cuda_csr_spmm_f32(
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
    let kern = compile_sparse_fn(ctx, "synop_csr_spmm_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        crow.buffer(),
        col_idx.buffer(),
        vals.buffer(),
        rhs.buffer(),
        out.buffer(),
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [n.div_ceil(32) as u32, m.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[m as u64, n as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_coo_spmm_f32(
    ctx: &ComputeContext,
    row_idx: &DenseTensor,
    col_idx: &DenseTensor,
    vals: &DenseTensor,
    rhs: &DenseTensor,
    out: &DenseTensor,
    nnz: usize,
    n: usize,
) -> ComputeResult<()> {
    if nnz == 0 || n == 0 {
        return Ok(());
    }
    let kern = compile_sparse_fn(ctx, "synop_coo_spmm_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        row_idx.buffer(),
        col_idx.buffer(),
        vals.buffer(),
        rhs.buffer(),
        out.buffer(),
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [n.div_ceil(32) as u32, nnz.div_ceil(8) as u32, 1];
    grid.block = [32, 8, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[nnz as u64, n as u64]),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
