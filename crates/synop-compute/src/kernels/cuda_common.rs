//! Shared CUDA device/PTX helpers and Rust launcher utilities.
//!
//! Centralizes:
//! - `CUDA_COMMON_PTX_HELPERS` (warp reductions, BF16/F16/FP8/NVFP4 conversions, Tensor Core PTX)
//! - `compile_cuda_with_common` (deduplicated NVRTC source assembly & caching)
//! - `float_dtype_code` (single source of truth for F32=0, BF16=1, F16=2 shader dispatch)
//! - `launch_1d` / `launch_grid` (zero-boilerplate CUDA kernel launch helpers)

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::tensor::{ComputeContext, ComputeError, ComputeResult};

/// Common warp reductions + BF16/F16/FP8/NVFP4 conversions + Tensor Core PTX helpers.
pub const CUDA_COMMON_PTX_HELPERS: &str = include_str!("shaders/common_ptx.cuh");

/// Compiles (or fetches cached) an NVRTC kernel with `CUDA_COMMON_PTX_HELPERS` prepended.
pub fn compile_cuda_with_common(
    ctx: &ComputeContext,
    cache: &OnceLock<String>,
    body: &str,
    entry: &'static str,
) -> ComputeResult<Arc<dyn CompiledKernel>> {
    let src = cache.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{body}"));
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, src.as_bytes())
}

/// Maps standard floating-point dtypes to the shared shader code (`F32=0`, `BF16=1`, `F16=2`).
#[inline]
pub fn float_dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        _ => Err(ComputeError::InvalidArgument(
            "CUDA kernel supports F32, BF16, F16 dtypes",
        )),
    }
}

/// Launches a 1D CUDA kernel with `ceil(total_threads / block_size)` blocks.
#[inline]
pub fn launch_1d(
    ctx: &ComputeContext,
    kern: &Arc<dyn CompiledKernel>,
    total_threads: u64,
    block_size: u32,
    bufs: &[&dyn DeviceBuffer],
    scalars: &[u64],
) -> ComputeResult<()> {
    if total_threads == 0 {
        return Ok(());
    }
    let blocks = total_threads.div_ceil(block_size as u64) as u32;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(blocks, block_size), bufs, scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

/// Launches a CUDA kernel with an explicit `LaunchGrid`.
#[inline]
pub fn launch_grid(
    ctx: &ComputeContext,
    kern: &Arc<dyn CompiledKernel>,
    grid: LaunchGrid,
    bufs: &[&dyn DeviceBuffer],
    scalars: &[u64],
) -> ComputeResult<()> {
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, bufs, scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}
