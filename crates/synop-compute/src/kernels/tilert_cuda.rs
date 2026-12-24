//! TileRT: Tile-Level Fused Decode Megakernel Launchers (`RMSNorm+GEMV` BF16/NVFP4 & `RMSNorm+SwiGLU` NVFP4).

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda_common::compile_cuda_with_common;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const TILERT_DECODE_CUDA_BODY: &str = include_str!("shaders/tilert_decode.cu");

fn compile_tilert_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, TILERT_DECODE_CUDA_BODY, entry)
}

/// TileRT Fused `RMSNorm(x, w_norm) -> x_norm @ W_proj^T (+ residual)` in BF16 (1 kernel, 0 intermediate HBM).
pub fn cuda_tilert_rmsnorm_gemv_bf16(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_norm: &DenseTensor,
    w_proj: &DenseTensor,
    residual: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 2 || w_proj.rank() != 2 {
        return Err(ComputeError::InvalidArgument("tilert_rmsnorm_gemv_bf16 expects 2D [M, K] and [N, K]"));
    }
    let (m, k) = (x.dims()[0], x.dims()[1]);
    let n = w_proj.dims()[0];
    if w_proj.dims()[1] != k || w_norm.numel() != k {
        return Err(ComputeError::InvalidArgument("tilert_rmsnorm_gemv_bf16 K mismatch"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::BF16)?;
    let kern = compile_tilert_fn(ctx, "synop_tilert_rmsnorm_gemv_bf16")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [m as u32, n.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    grid.shared_mem_bytes = (k * 4) as u32;
    let bufs: [&dyn DeviceBuffer; 5] = [
        x.buffer(),
        w_norm.buffer(),
        w_proj.buffer(),
        residual.map_or(out.buffer(), |r| r.buffer()),
        out.buffer(),
    ];
    let scalars = [
        m as u64,
        n as u64,
        k as u64,
        eps.to_bits() as u64,
        u64::from(residual.is_some()),
    ];
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(out)
}

/// TileRT Fused `RMSNorm(x, w_norm) -> NVFP4 register-dequant GEMV (+ residual)` (4x less weight HBM!).
#[allow(clippy::too_many_arguments)]
pub fn cuda_tilert_rmsnorm_gemv_nvfp4(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_norm: &DenseTensor,
    w_fp4: &DenseTensor,
    w_scales: &DenseTensor,
    residual: Option<&DenseTensor>,
    n: usize,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 2 {
        return Err(ComputeError::InvalidArgument("tilert_rmsnorm_gemv_nvfp4 expects 2D [M, K]"));
    }
    let (m, k) = (x.dims()[0], x.dims()[1]);
    if k == 0 || (k % 16 != 0) || w_norm.numel() != k {
        return Err(ComputeError::InvalidArgument("tilert_rmsnorm_gemv_nvfp4 requires K multiple of 16"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::BF16)?;
    let kern = compile_tilert_fn(ctx, "synop_tilert_rmsnorm_gemv_nvfp4")?;
    let m_tile = m.min(8);
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [m.div_ceil(8) as u32, n.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    grid.shared_mem_bytes = (m_tile * k * 4) as u32;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        w_norm.buffer(),
        w_fp4.buffer(),
        w_scales.buffer(),
        residual.map_or(out.buffer(), |r| r.buffer()),
        out.buffer(),
    ];
    let scalars = [
        m as u64,
        n as u64,
        k as u64,
        eps.to_bits() as u64,
        u64::from(residual.is_some()),
    ];
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(out)
}

/// TileRT Fused `RMSNorm(x, w_norm) -> silu(x_norm @ Wg_fp4^T) * (x_norm @ Wu_fp4^T)` in 1 kernel launch!
#[allow(clippy::too_many_arguments)]
pub fn cuda_tilert_rmsnorm_swiglu_nvfp4(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_norm: &DenseTensor,
    wg_fp4: &DenseTensor,
    wg_scales: &DenseTensor,
    wu_fp4: &DenseTensor,
    wu_scales: &DenseTensor,
    n: usize,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 2 {
        return Err(ComputeError::InvalidArgument("tilert_rmsnorm_swiglu_nvfp4 expects 2D [M, K]"));
    }
    let (m, k) = (x.dims()[0], x.dims()[1]);
    if k == 0 || (k % 16 != 0) || w_norm.numel() != k {
        return Err(ComputeError::InvalidArgument("tilert_rmsnorm_swiglu_nvfp4 requires K multiple of 16"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::BF16)?;
    let kern = compile_tilert_fn(ctx, "synop_tilert_rmsnorm_swiglu_nvfp4")?;
    let m_tile = m.min(8);
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [m.div_ceil(8) as u32, n.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    grid.shared_mem_bytes = (m_tile * k * 4) as u32;
    let bufs: [&dyn DeviceBuffer; 7] = [
        x.buffer(),
        w_norm.buffer(),
        wg_fp4.buffer(),
        wg_scales.buffer(),
        wu_fp4.buffer(),
        wu_scales.buffer(),
        out.buffer(),
    ];
    let scalars = [m as u64, n as u64, k as u64, eps.to_bits() as u64];
    ctx.device().launch(ctx.stream().as_ref(), kern.as_ref(), &KernelArgs::new(grid, &bufs, &scalars), &ctx.exec_ctx())?;
    Ok(out)
}
