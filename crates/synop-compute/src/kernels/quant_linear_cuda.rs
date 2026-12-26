//! CUDA NVRTC Launchers for Unified Quantized Block Linear Layers
//! (GGUF `Q4_0`, `Q8_0`, `Q4_K`, `Q6_K` and canonical Group-INT4).

use std::sync::{Arc, OnceLock};

use synop_hal::{CompiledKernel, DeviceBuffer, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, float_dtype_code, launch_grid};
use crate::quant_linear_ops::GgufQuantFormat;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

/// Raw CUDA NVRTC shader body (prepended with `common_ptx.cuh` at compile time).
pub const QUANT_LINEAR_CUDA_SRC: &str = include_str!("shaders/quant_linear.cu");

fn compile_quant_linear_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, QUANT_LINEAR_CUDA_SRC, entry)
}

/// Dispatches warp-cooperative GGUF quantized linear (`Q4_0`, `Q8_0`, `Q4_K`, `Q6_K`) on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn cuda_quantized_linear_gguf(
    ctx: &ComputeContext,
    x: &DenseTensor,
    raw_blocks_u8: &DenseTensor,
    out_features: usize,
    in_features: usize,
    fmt: GgufQuantFormat,
    bias: Option<&DenseTensor>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let m_rows = x.numel() / in_features;
    if m_rows == 0 || out_features == 0 {
        return Ok(());
    }
    let blocks_per_row = in_features / fmt.block_elems();
    let x_dc = float_dtype_code(x.dtype())?;
    let (bias_buf, has_bias, bias_dc): (&dyn DeviceBuffer, u64, u64) = match bias {
        Some(b) => (b.buffer(), 1u64, float_dtype_code(b.dtype())?),
        None => (out.buffer(), 0u64, 0u64),
    };

    let use_tile8 = m_rows >= 4;
    let entry = match (fmt, use_tile8) {
        (GgufQuantFormat::Q4_0, false) => "synop_gguf_q4_0_linear",
        (GgufQuantFormat::Q8_0, false) => "synop_gguf_q8_0_linear",
        (GgufQuantFormat::Q4_K, false) => "synop_gguf_q4_k_linear",
        (GgufQuantFormat::Q6_K, false) => "synop_gguf_q6_k_linear",
        (GgufQuantFormat::Q4_0, true) => "synop_gguf_q4_0_linear_tile8",
        (GgufQuantFormat::Q8_0, true) => "synop_gguf_q8_0_linear_tile8",
        (GgufQuantFormat::Q4_K, true) => "synop_gguf_q4_k_linear_tile8",
        (GgufQuantFormat::Q6_K, true) => "synop_gguf_q6_k_linear_tile8",
    };
    let kern = compile_quant_linear_fn(ctx, entry)?;
    let bufs: [&dyn DeviceBuffer; 4] = [raw_blocks_u8.buffer(), x.buffer(), bias_buf, out.buffer()];
    let scalars = [
        m_rows as u64,
        out_features as u64,
        blocks_per_row as u64,
        x_dc,
        has_bias,
        bias_dc,
    ];
    let grid_y = if use_tile8 {
        m_rows.div_ceil(8) as u32
    } else {
        m_rows as u32
    };
    let grid = LaunchGrid {
        grid: [out_features.div_ceil(4) as u32, grid_y, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    launch_grid(ctx, &kern, grid, &bufs, &scalars)
}

/// Dispatches warp-cooperative canonical Group-INT4 fused dequant-linear on CUDA.
#[allow(clippy::too_many_arguments)]
pub fn cuda_quantized_linear_group_int4(
    ctx: &ComputeContext,
    x: &DenseTensor,
    qweight_u32: &DenseTensor,
    scales: &DenseTensor,
    qzeros_u32: Option<&DenseTensor>,
    group_size: usize,
    bias: Option<&DenseTensor>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let out_features = qweight_u32.dims()[0];
    let in_features = qweight_u32.dims()[1] * 8;
    let m_rows = x.numel() / in_features;
    if m_rows == 0 || out_features == 0 {
        return Ok(());
    }
    let x_dc = float_dtype_code(x.dtype())?;
    let scales_dc = float_dtype_code(scales.dtype())?;
    let (qz_buf, has_qzeros): (&dyn DeviceBuffer, u64) = match qzeros_u32 {
        Some(qz) => (qz.buffer(), 1u64),
        None => (qweight_u32.buffer(), 0u64),
    };
    let (bias_buf, has_bias, bias_dc): (&dyn DeviceBuffer, u64, u64) = match bias {
        Some(b) => (b.buffer(), 1u64, float_dtype_code(b.dtype())?),
        None => (out.buffer(), 0u64, 0u64),
    };

    let use_tile8 = m_rows >= 4;
    let entry = if use_tile8 {
        "synop_group_int4_linear_tile8"
    } else {
        "synop_group_int4_linear"
    };
    let kern = compile_quant_linear_fn(ctx, entry)?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        qweight_u32.buffer(),
        scales.buffer(),
        qz_buf,
        x.buffer(),
        bias_buf,
        out.buffer(),
    ];
    let scalars = [
        m_rows as u64,
        out_features as u64,
        in_features as u64,
        group_size as u64,
        x_dc,
        scales_dc,
        has_qzeros,
        has_bias,
        bias_dc,
    ];
    let grid_y = if use_tile8 {
        m_rows.div_ceil(8) as u32
    } else {
        m_rows as u32
    };
    let grid = LaunchGrid {
        grid: [out_features.div_ceil(4) as u32, grid_y, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    launch_grid(ctx, &kern, grid, &bufs, &scalars)
}
