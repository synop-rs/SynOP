//! CUDA NVRTC & cuBLASLt Launchers for Phase 2 Fast FP8 Scaled Linear and Fused Decode Micro-Ops.

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, float_dtype_code, launch_1d, launch_grid};
use crate::kernels::dtype_cuda::cuda_fp8_tensorcore_gemm_raw;
use crate::tensor::{ComputeContext, ComputeResult, DenseTensor};

/// Raw CUDA NVRTC shader body (prepended with `common_ptx.cuh` at compile time).
pub const FUSED_DECODE_CUDA_SRC: &str = include_str!("shaders/fused_decode.cu");

fn compile_fused_decode_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, FUSED_DECODE_CUDA_SRC, entry)
}

/// Dispatches FP8 scaled linear on CUDA:
/// - `M >= 16`, `N % 16 == 0`, `K % 16 == 0` on SM89+ with cuBLASLt:
///   Zero-host-sync GPU absmax + FP8 quantize -> `cuBLASLt` FP8 Tensor Core GEMM -> fused epilogue.
/// - `K % 16 == 0`, `x.dtype()` in `{F32, BF16}`, 16-byte aligned pointers:
///   - `M == 1`: 16-byte vectorized (`uint4` weights + `4x float4` / `2x uint4` activations)
///     `synop_fp8_warp_gemv_vec16`
///   - `M >= 2`: register-tiled `TILE_M = 4` `synop_fp8_warp_gemv_vec16_tile4` reusing
///     dequantized FP8 weights across up to 4 activation rows
/// - Fallback (`K % 16 != 0`, `F16`, or unaligned):
///   Warp-cooperative `synop_fp8_warp_gemv` with 4-byte vectorized loads & zero dequant buffer.
#[allow(clippy::too_many_arguments)]
pub fn cuda_fp8_scaled_linear(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_fp8: &DenseTensor,
    w_scale: &DenseTensor,
    is_e5m2: bool,
    bias: Option<&DenseTensor>,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n_cols = w_fp8.dims()[0];
    let k_dim = w_fp8.dims()[1];
    let m_rows = x.numel() / k_dim;
    if m_rows == 0 || n_cols == 0 {
        return Ok(());
    }

    let x_dc = float_dtype_code(x.dtype())?;
    let is_per_row = w_scale.numel() == n_cols && n_cols > 1;
    let (bias_buf, has_bias, bias_dc): (&dyn DeviceBuffer, u64, u64) = match bias {
        Some(b) => (b.buffer(), 1u64, float_dtype_code(b.dtype())?),
        None => (out.buffer(), 0u64, 0u64),
    };

    let prof = ctx.device().capabilities().arch_profile();
    let use_tensorcore = m_rows >= 16
        && n_cols % 16 == 0
        && k_dim % 16 == 0
        && prof.supports_fp8_tensorcore
        && ctx.cuda_blas().is_some();

    if use_tensorcore {
        // 1. Zero-host-sync GPU absmax reduction + padded FP8 E4M3FN activation quantization
        let m_pad = m_rows.div_ceil(16) * 16;
        let amax_u32 = DenseTensor::allocate(ctx, &[1], ScalarDType::U32)?;
        let x_scale_dev = DenseTensor::allocate(ctx, &[1], ScalarDType::F32)?;
        let one_dev = DenseTensor::allocate(ctx, &[1], ScalarDType::F32)?;
        let x_fp8 = DenseTensor::allocate(ctx, &[m_pad as i64, k_dim as i64], ScalarDType::F8E4M3FN)?;

        let k_zero = compile_fused_decode_fn(ctx, "synop_fp8_zero_u32_one")?;
        launch_1d(ctx, &k_zero, 1, 1, &[amax_u32.buffer()], &[])?;

        let total_x = m_rows * k_dim;
        let red_blocks = total_x.div_ceil(256).clamp(1, 256) as u32;
        let k_amax = compile_fused_decode_fn(ctx, "synop_fp8_reduce_absmax_typed")?;
        launch_grid(
            ctx,
            &k_amax,
            LaunchGrid::new_1d(red_blocks, 256),
            &[x.buffer(), amax_u32.buffer()],
            &[total_x as u64, x_dc],
        )?;

        let total_pad = m_pad * k_dim;
        let k_quant = compile_fused_decode_fn(ctx, "synop_fp8_quantize_x_padded")?;
        launch_1d(
            ctx,
            &k_quant,
            total_pad as u64,
            256,
            &[
                x.buffer(),
                amax_u32.buffer(),
                x_fp8.buffer(),
                x_scale_dev.buffer(),
                one_dev.buffer(),
            ],
            &[m_rows as u64, m_pad as u64, k_dim as u64, x_dc],
        )?;

        // 2. cuBLASLt hardware FP8 Tensor Core GEMM
        let w_dtype = if is_e5m2 {
            ScalarDType::F8E5M2
        } else {
            ScalarDType::F8E4M3FN
        };
        let w_scale_tc = if is_per_row { &one_dev } else { w_scale };
        let gemm_out = cuda_fp8_tensorcore_gemm_raw(
            ctx,
            &x_fp8,
            w_fp8,
            ScalarDType::F8E4M3FN,
            w_dtype,
            ScalarDType::F32,
            Some(&x_scale_dev),
            Some(w_scale_tc),
            false,
        )?;

        // 3. Fused epilogue: slice valid M rows, apply per-channel scale + bias, store in x.dtype()
        let k_epi = compile_fused_decode_fn(ctx, "synop_fp8_epilogue_typed")?;
        let total_out = m_rows * n_cols;
        launch_1d(
            ctx,
            &k_epi,
            total_out as u64,
            256,
            &[gemm_out.buffer(), w_scale.buffer(), bias_buf, out.buffer()],
            &[
                m_rows as u64,
                n_cols as u64,
                u64::from(is_per_row),
                has_bias,
                bias_dc,
                x_dc,
            ],
        )?;
        return Ok(());
    }

    // Fast warp-cooperative FP8 GEMV / small-batch GEMM path:
    // - 16-byte vectorized (`uint4` weights + `4x float4` F32 / `2x uint4` BF16 activations)
    //   when `k_dim % 16 == 0`, `x` is F32 or BF16, and both buffers are 16-byte aligned.
    //   - `m_rows == 1`: single-row `synop_fp8_warp_gemv_vec16`
    //   - `m_rows >= 2`: `TILE_M = 4` register-tiled `synop_fp8_warp_gemv_vec16_tile4`
    // - Fallback (`k_dim % 16 != 0`, `F16`, or unaligned): `synop_fp8_warp_gemv`
    let use_vec16 = k_dim % 16 == 0
        && matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16)
        && x.storage_offset() == 0
        && w_fp8.storage_offset() == 0
        && ((x.buffer().raw_ptr() as usize) & 15) == 0
        && ((w_fp8.buffer().raw_ptr() as usize) & 15) == 0;
    let use_tile4 = use_vec16 && m_rows >= 2;
    let entry = if use_tile4 {
        "synop_fp8_warp_gemv_vec16_tile4"
    } else if use_vec16 {
        "synop_fp8_warp_gemv_vec16"
    } else {
        "synop_fp8_warp_gemv"
    };
    let kern = compile_fused_decode_fn(ctx, entry)?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        x.buffer(),
        w_fp8.buffer(),
        w_scale.buffer(),
        bias_buf,
        out.buffer(),
    ];
    let scalars = [
        m_rows as u64,
        n_cols as u64,
        k_dim as u64,
        x_dc,
        u64::from(is_e5m2),
        u64::from(w_scale.numel() == n_cols),
        has_bias,
        bias_dc,
    ];
    let grid_y = if use_tile4 {
        m_rows.div_ceil(4) as u32
    } else {
        m_rows as u32
    };
    let grid = LaunchGrid {
        grid: [n_cols.div_ceil(4) as u32, grid_y, 1],
        block: [128, 1, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    launch_grid(ctx, &kern, grid, &bufs, &scalars)
}

/// Dispatches single-launch fused residual add + RMSNorm on CUDA.
pub fn cuda_fused_residual_rmsnorm(
    ctx: &ComputeContext,
    residual: &DenseTensor,
    delta: &DenseTensor,
    weight: &DenseTensor,
    eps: f32,
    new_residual: &mut DenseTensor,
    normed: &mut DenseTensor,
) -> ComputeResult<()> {
    let hidden = residual.dims()[residual.rank() - 1];
    let rows = residual.numel() / hidden;
    if rows == 0 || hidden == 0 {
        return Ok(());
    }
    let x_dc = float_dtype_code(residual.dtype())?;
    let w_dc = float_dtype_code(weight.dtype())?;
    let kern = compile_fused_decode_fn(ctx, "synop_fused_residual_rmsnorm_typed")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        residual.buffer(),
        delta.buffer(),
        weight.buffer(),
        new_residual.buffer(),
        normed.buffer(),
    ];
    let scalars = [
        rows as u64,
        hidden as u64,
        eps.to_bits() as u64,
        x_dc,
        w_dc,
    ];
    launch_grid(ctx, &kern, LaunchGrid::new_1d(rows as u32, 256), &bufs, &scalars)
}

/// Dispatches single-launch fused typed SiLU-Mul (`silu(gate) * up`) on CUDA.
pub fn cuda_fused_silu_mul(
    ctx: &ComputeContext,
    gate: &DenseTensor,
    up: &DenseTensor,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let n = gate.numel();
    if n == 0 {
        return Ok(());
    }
    let x_dc = float_dtype_code(gate.dtype())?;
    let kern = compile_fused_decode_fn(ctx, "synop_fused_silu_mul_typed")?;
    let bufs: [&dyn DeviceBuffer; 3] = [gate.buffer(), up.buffer(), out.buffer()];
    launch_1d(ctx, &kern, n as u64, 256, &bufs, &[n as u64, x_dc])
}
