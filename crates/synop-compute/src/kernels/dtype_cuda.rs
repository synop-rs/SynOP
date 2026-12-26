//! Native CUDA NVRTC multi-DType kernels (zero FP32-only hardcoding):
//! - Native GPU cast across `F64/F32/F16/BF16/I64/I32/I16/I8/U64/U32/U16/U8/Bool`
//! - Native GPU N-D broadcast binary ops (`Add/Sub/Mul/Div/Max/Min`) for `F64`, `F16`, `BF16`, `I64`, `I32`, `I16`, `I8`, `U32`, `U16`, `U8`, `Bool`
//! - Native GPU typed `matmul` (`F64`, `F16` w/ F32 accum, `BF16` w/ F32 accum, `I64`, `I32`)
//! - Native GPU typed axis `sum` reduction (`F64`, `F16`, `BF16`, `I64`, `I32`)
//! - Native GPU fused dequant-GEMM for `NVFP4` (`16e + E4M3/F32 scale`), `MXFP4` (`32e + E8M0/F32 scale`), `NF4`, `BnbFp4`, and `HqqInt4`!

use std::sync::{Arc, OnceLock};

use synop_dtype::{QuantScheme, ScalarDType};
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, LaunchGrid};

use crate::kernels::cuda_common::compile_cuda_with_common;
use crate::kernels::tensor_core_cpu::{BinaryBroadcastOp, BroadcastPlan};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const CUDA_MULTI_DTYPE_SRC: &str = include_str!("shaders/multi_dtype.cu");

fn compile_dt_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, CUDA_MULTI_DTYPE_SRC, entry)
}

/// Maps GPU-native scalar types to the NVRTC kernel type code (`0..=12`).
pub fn gpu_native_type_code(dt: ScalarDType) -> Option<u64> {
    match dt {
        ScalarDType::Bool => Some(0),
        ScalarDType::U8 => Some(1),
        ScalarDType::I8 => Some(2),
        ScalarDType::U16 => Some(3),
        ScalarDType::I16 => Some(4),
        ScalarDType::U32 => Some(5),
        ScalarDType::I32 => Some(6),
        ScalarDType::U64 => Some(7),
        ScalarDType::I64 => Some(8),
        ScalarDType::F16 => Some(9),
        ScalarDType::BF16 => Some(10),
        ScalarDType::F32 => Some(11),
        ScalarDType::F64 => Some(12),
        ScalarDType::F8E4M3FN => Some(13),
        ScalarDType::F8E5M2 => Some(14),
        ScalarDType::F8E4M3FNUZ => Some(15),
        ScalarDType::F8E5M2FNUZ => Some(16),
        ScalarDType::F8E8M0FNU => Some(17),
        ScalarDType::F8E5M3FNU => Some(18),
        ScalarDType::C32 => Some(19),
        ScalarDType::BC32 => Some(20),
        ScalarDType::C64 => Some(21),
        ScalarDType::C128 => Some(22),
        _ => None,
    }
}

pub fn cuda_cast_dense(
    ctx: &ComputeContext,
    src: &DenseTensor,
    target: ScalarDType,
) -> ComputeResult<Option<DenseTensor>> {
    let (Some(stc), Some(dtc)) = (gpu_native_type_code(src.dtype()), gpu_native_type_code(target)) else {
        return Ok(None);
    };
    let dims: Vec<i64> = src.dims()[..src.rank()].iter().map(|&d| d as i64).collect();
    let out = DenseTensor::allocate(ctx, &dims, target)?;
    let n = src.numel();
    if n > 0 {
        let k = compile_dt_fn(ctx, "synop_dt_cast")?;
        let bufs: [&dyn DeviceBuffer; 2] = [src.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, stc, dtc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

pub fn cuda_binary_broadcast_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    plan: &BroadcastPlan,
    op: BinaryBroadcastOp,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(tc) = gpu_native_type_code(a.dtype()) else {
        return Ok(None);
    };
    if a.dtype() != b.dtype() {
        return Err(ComputeError::InvalidArgument("cuda_binary_broadcast_typed expects pre-promoted matching dtypes"));
    }
    let out = DenseTensor::allocate(ctx, &plan.out_dims, a.dtype())?;
    let n = out.numel();
    if n > 0 {
        let same_shape = a.rank() == b.rank() && a.dims()[..a.rank()] == b.dims()[..b.rank()];
        if same_shape && matches!(op, BinaryBroadcastOp::Add) {
            let fast = match a.dtype() {
                ScalarDType::I32 if n % 4 == 0 => Some(("synop_dt_add_i32_vec4", n / 4)),
                ScalarDType::I64 if n % 2 == 0 => Some(("synop_dt_add_i64_vec2", n / 2)),
                ScalarDType::U8 if n % 16 == 0 => Some(("synop_dt_add_u8_vec16", n / 16)),
                ScalarDType::F64 if n % 2 == 0 => Some(("synop_dt_add_f64_vec2", n / 2)),
                _ => None,
            };
            if let Some((entry, nv)) = fast {
                let k = compile_dt_fn(ctx, entry)?;
                let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
                ctx.device().launch(
                    ctx.stream().as_ref(),
                    k.as_ref(),
                    &KernelArgs::new(LaunchGrid::new_1d(nv.div_ceil(256) as u32, 256), &bufs, &[nv as u64]),
                    &ctx.exec_ctx(),
                )?;
                return Ok(Some(out));
            }
        }
        let mut meta = [0u64; 24];
        for d in 0..plan.rank {
            meta[d] = plan.out_shape[d] as u64;
            meta[8 + d] = plan.a_strides[d] as u64;
            meta[16 + d] = plan.b_strides[d] as u64;
        }
        let meta_t = DenseTensor::from_slice(ctx, &[24], &meta)?;
        let k = compile_dt_fn(ctx, "synop_dt_binary_bcast")?;
        let bufs: [&dyn DeviceBuffer; 4] = [a.buffer(), b.buffer(), out.buffer(), meta_t.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            k.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(n.div_ceil(256) as u32, 256),
                &bufs,
                &[n as u64, plan.rank as u64, op as u64, tc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

pub fn cuda_matmul_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    trans_b: bool,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(tc) = gpu_native_type_code(a.dtype()) else {
        return Ok(None);
    };
    if a.rank() != 2 || b.rank() != 2 || a.dtype() != b.dtype() {
        return Err(ComputeError::InvalidArgument("cuda_matmul_typed requires 2D tensors of matching dtype"));
    }
    let (m, k) = (a.dims()[0], a.dims()[1]);
    let (n, kb) = if trans_b { (b.dims()[0], b.dims()[1]) } else { (b.dims()[1], b.dims()[0]) };
    if k != kb {
        return Err(ComputeError::InvalidArgument("matmul inner dimension mismatch"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], a.dtype())?;
    if m > 0 && n > 0 {
        let kern = compile_dt_fn(ctx, "synop_dt_matmul")?;
        let bufs: [&dyn DeviceBuffer; 3] = [a.buffer(), b.buffer(), out.buffer()];
        let grid = LaunchGrid {
            grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
            block: [16, 16, 1],
            shared_mem_bytes: 0,
            cluster_dims: [1, 1, 1],
            flags: 0,
        };
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                grid,
                &bufs,
                &[m as u64, k as u64, n as u64, u64::from(trans_b), tc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

pub fn cuda_reduce_axis_typed(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(tc) = gpu_native_type_code(x.dtype()) else {
        return Ok(None);
    };
    if dim >= x.rank() {
        return Err(ComputeError::InvalidArgument("reduce dim out of bounds"));
    }
    let xd = x.dims();
    let outer: usize = xd[..dim].iter().product::<usize>().max(1);
    let dim_sz = xd[dim];
    let inner: usize = xd[dim + 1..x.rank()].iter().product::<usize>().max(1);
    let mut out_dims = Vec::new();
    for (i, &dim_val) in xd[..x.rank()].iter().enumerate() {
        if i == dim {
            if keepdim {
                out_dims.push(1i64);
            }
        } else {
            out_dims.push(dim_val as i64);
        }
    }
    if out_dims.is_empty() {
        out_dims.push(1);
    }
    let out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let total = outer * inner;
    if total > 0 {
        let kern = compile_dt_fn(ctx, "synop_dt_reduce_axis")?;
        let bufs: [&dyn DeviceBuffer; 2] = [x.buffer(), out.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
                &bufs,
                &[outer as u64, dim_sz as u64, inner as u64, u64::from(is_mean), tc],
            ),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(Some(out))
}

/// Native GPU fused quantized matmul for `NVFP4`, `MXFP4`, `NF4`, `BnbFp4`, and `HqqInt4`.
/// Returns `Ok(None)` for other schemes so Tier-3 universal fallback handles all 26 schemes.
pub fn cuda_quant_matmul_f32_native(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_quant: &DenseTensor,
) -> ComputeResult<Option<DenseTensor>> {
    let Some(scheme) = w_quant.quant_scheme() else {
        return Ok(None);
    };
    let mode = match scheme {
        QuantScheme::Nvfp4E2M1 => 0u64,
        QuantScheme::Mxfp4E2M1 => 1u64,
        QuantScheme::Nf4 => 2u64,
        QuantScheme::BnbFp4 => 3u64,
        QuantScheme::HqqInt4 => 4u64,
        _ => return Ok(None),
    };
    let Some(sbuf) = w_quant.quant_scales_buf() else {
        return Ok(None);
    };
    let x_f32 = if x.dtype() == ScalarDType::F32 { x.clone() } else { x.cast(ctx, ScalarDType::F32)? };
    if x_f32.rank() != 2 || w_quant.rank() != 2 {
        return Err(ComputeError::InvalidArgument("quant_matmul requires 2D X[M,K] and W[N,K]"));
    }
    let (m, k) = (x_f32.dims()[0], x_f32.dims()[1]);
    let (n, kw) = (w_quant.dims()[0], w_quant.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("quant_matmul K dimension mismatch"));
    }
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
    let kern = compile_dt_fn(ctx, "synop_dt_quant_matmul_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [x_f32.buffer(), w_quant.buffer(), sbuf, out.buffer()];
    let grid = LaunchGrid {
        grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
        block: [16, 16, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[m as u64, n as u64, k as u64, mode]),
        &ctx.exec_ctx(),
    )?;
    Ok(Some(out))
}

/// Native GPU 16x16 shared-memory tiled fused FP8 (`E4M3` / `E5M2`) dequant-GEMM:
/// `Y[M, N] = X_f32[M, K] @ (scales * dequant_fp8(W_u8[N, K]))^T`.
pub fn cuda_fp8_gemm_f32_native(
    ctx: &ComputeContext,
    x_f32: &DenseTensor,
    w_fp8_bytes: &DenseTensor,
    scales_f32: &DenseTensor,
    is_e5m2: bool,
) -> ComputeResult<DenseTensor> {
    if x_f32.rank() != 2 || w_fp8_bytes.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_gemm_f32_native requires 2D X[M,K] and W_fp8[N,K]",
        ));
    }
    let (m, k) = (x_f32.dims()[0], x_f32.dims()[1]);
    let (n, kw) = (w_fp8_bytes.dims()[0], w_fp8_bytes.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("cuda_fp8_gemm_f32_native K mismatch"));
    }
    let per_row_scale = u64::from(scales_f32.numel() == n);
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], ScalarDType::F32)?;
    let kern = compile_dt_fn(ctx, "synop_dt_fp8_gemm_f32")?;
    let bufs: [&dyn DeviceBuffer; 4] = [
        x_f32.buffer(),
        w_fp8_bytes.buffer(),
        scales_f32.buffer(),
        out.buffer(),
    ];
    let grid = LaunchGrid {
        grid: [n.div_ceil(16) as u32, m.div_ceil(16) as u32, 1],
        block: [16, 16, 1],
        shared_mem_bytes: 0,
        cluster_dims: [1, 1, 1],
        flags: 0,
    };
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &bufs,
            &[m as u64, n as u64, k as u64, u64::from(is_e5m2), per_row_scale],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// Native **Hopper / Ada / Blackwell Tensor Core FP8 GEMM** via `libcublasLt.so.12`:
/// `D[M, N] = (x_scale * X_fp8[M, K]) @ (w_scale * W_fp8[N, K])^T`.
///
/// - Requires `M, N, K` to be multiples of 16 and `arch_profile.supports_fp8_tensorcore`.
/// - Supports `E4M3 x E4M3`, `E4M3 x E5M2`, and `E5M2 x E4M3` with optional Hopper `FAST_ACCUM`.
/// - Outputs `ScalarDType::F32` or `ScalarDType::BF16`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_fp8_tensorcore_gemm_raw(
    ctx: &ComputeContext,
    x_fp8: &DenseTensor,
    w_fp8_t: &DenseTensor,
    x_dtype: ScalarDType,
    w_dtype: ScalarDType,
    out_dtype: ScalarDType,
    x_scale_dev: Option<&DenseTensor>,
    w_scale_dev: Option<&DenseTensor>,
    fast_accum: bool,
) -> ComputeResult<DenseTensor> {
    if x_fp8.rank() != 2 || w_fp8_t.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw requires 2D X[M,K] and W[N,K]",
        ));
    }
    let (m, k) = (x_fp8.dims()[0], x_fp8.dims()[1]);
    let (n, kw) = (w_fp8_t.dims()[0], w_fp8_t.dims()[1]);
    if m == 0 || n == 0 || k == 0 || k != kw || (m % 16 != 0) || (n % 16 != 0) || (k % 16 != 0) {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw requires non-empty matching K and M,N,K multiples of 16",
        ));
    }
    let dev = ctx.device_handle();
    if x_fp8.buffer().device() != dev || w_fp8_t.buffer().device() != dev {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw requires X and W on the same device",
        ));
    }
    if x_fp8.buffer().byte_len() < m * k || w_fp8_t.buffer().byte_len() < n * k {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_gemm_raw buffer byte length smaller than M*K or N*K",
        ));
    }
    if let Some(xs) = x_scale_dev {
        if xs.buffer().device() != dev || xs.buffer().byte_len() < 4 {
            return Err(ComputeError::InvalidArgument(
                "cuda_fp8_tensorcore_gemm_raw x_scale must be an f32 tensor on the same device",
            ));
        }
    }
    if let Some(ws) = w_scale_dev {
        if ws.buffer().device() != dev || ws.buffer().byte_len() < 4 {
            return Err(ComputeError::InvalidArgument(
                "cuda_fp8_tensorcore_gemm_raw w_scale must be an f32 tensor on the same device",
            ));
        }
    }
    let blas = ctx
        .cuda_blas()
        .ok_or(ComputeError::InvalidArgument("cuBLASLt unavailable on CUDA context"))?;
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], out_dtype)?;
    blas.gemm_row_major_fp8(
        ctx.stream().as_ref(),
        m,
        n,
        k,
        x_dtype,
        w_dtype,
        out_dtype,
        fast_accum,
        1.0,
        x_fp8.buffer(),
        w_fp8_t.buffer(),
        0.0,
        out.buffer(),
        x_scale_dev.map(|t| t.buffer()),
        w_scale_dev.map(|t| t.buffer()),
    )?;
    Ok(out)
}

/// High-throughput **FP8 Tensor Core Linear** (`F32` input -> GPU FP8 E4M3FN quant -> `cuBLASLt`
/// FP8 Tensor Core GEMM -> optional per-output-channel scale epilogue).
///
/// Automatically falls back to [`cuda_fp8_gemm_f32_native`] when dimensions are not 16-aligned
/// or when the GPU lacks FP8 Tensor Cores (SM < 89).
pub fn cuda_fp8_tensorcore_linear_f32(
    ctx: &ComputeContext,
    x_f32: &DenseTensor,
    w_fp8_bytes: &DenseTensor,
    scales_f32: &DenseTensor,
    is_e5m2: bool,
    x_absmax_hint: f32,
    fast_accum: bool,
) -> ComputeResult<DenseTensor> {
    if x_f32.rank() != 2 || w_fp8_bytes.rank() != 2 {
        return Err(ComputeError::InvalidArgument(
            "cuda_fp8_tensorcore_linear_f32 requires 2D X[M,K] and W_fp8[N,K]",
        ));
    }
    let (m, k) = (x_f32.dims()[0], x_f32.dims()[1]);
    let (n, kw) = (w_fp8_bytes.dims()[0], w_fp8_bytes.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("cuda_fp8_tensorcore_linear_f32 K mismatch"));
    }
    let prof = ctx.device().capabilities().arch_profile();
    if !prof.supports_fp8_tensorcore || ctx.cuda_blas().is_none() || (m % 16 != 0) || (n % 16 != 0) || (k % 16 != 0) {
        return cuda_fp8_gemm_f32_native(ctx, x_f32, w_fp8_bytes, scales_f32, is_e5m2);
    }

    // 1. Dynamic scalar scale for X_f32 -> FP8 E4M3FN (max representable = 448.0)
    let x_scale = (x_absmax_hint.max(1e-6) / 448.0f32).max(1e-6);
    let x_inv_scale = 1.0f32 / x_scale;
    let x_fp8 = DenseTensor::allocate(ctx, &[m as i64, k as i64], ScalarDType::F8E4M3FN)?;
    let q_kern = compile_dt_fn(ctx, "synop_dt_f32_to_fp8_e4m3_scaled")?;
    let total_x = m * k;
    let q_grid = LaunchGrid::new_1d(total_x.div_ceil(256) as u32, 256);
    let q_bufs: [&dyn DeviceBuffer; 2] = [x_f32.buffer(), x_fp8.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        q_kern.as_ref(),
        &KernelArgs::new(q_grid, &q_bufs, &[total_x as u64, x_inv_scale.to_bits() as u64]),
        &ctx.exec_ctx(),
    )?;

    // 2. cuBLASLt FP8 Tensor Core GEMM (E4M3 x E4M3 or E4M3 x E5M2)
    let x_scale_dev = DenseTensor::from_f32_slice(ctx, &[1], &[x_scale])?;
    let is_per_row = scales_f32.numel() == n;
    let one_dev = DenseTensor::from_f32_slice(ctx, &[1], &[1.0f32])?;
    let w_scale_dev = if is_per_row { &one_dev } else { scales_f32 };
    let w_dtype = if is_e5m2 { ScalarDType::F8E5M2 } else { ScalarDType::F8E4M3FN };
    let out = cuda_fp8_tensorcore_gemm_raw(
        ctx,
        &x_fp8,
        w_fp8_bytes,
        ScalarDType::F8E4M3FN,
        w_dtype,
        ScalarDType::F32,
        Some(&x_scale_dev),
        Some(w_scale_dev),
        fast_accum,
    )?;

    // 3. Apply per-output-channel scale epilogue on GPU when scales_f32 is [N]
    if is_per_row {
        let sc_kern = compile_dt_fn(ctx, "synop_dt_scale_cols_f32")?;
        let total_y = m * n;
        let sc_grid = LaunchGrid::new_1d(total_y.div_ceil(256) as u32, 256);
        let sc_bufs: [&dyn DeviceBuffer; 2] = [out.buffer(), scales_f32.buffer()];
        ctx.device().launch(
            ctx.stream().as_ref(),
            sc_kern.as_ref(),
            &KernelArgs::new(sc_grid, &sc_bufs, &[m as u64, n as u64]),
            &ctx.exec_ctx(),
        )?;
    }
    Ok(out)
}

/// Blackwell (SM100a / SM120a) native packed FP4 (`CUDA_R_4F_E2M1`) block-scaled Tensor Core GEMM
/// via `libcublasLt.so.12` (`CublasLtScaleMode::Vec16Ue4m3` for NVFP4 or `Vec32Ue8M0` for MXFP4).
#[allow(clippy::too_many_arguments)]
pub fn cuda_nvfp4_tensorcore_gemm_raw(
    ctx: &ComputeContext,
    a_fp4_packed: &DenseTensor,
    b_fp4_packed_t: &DenseTensor,
    a_scales_block: &DenseTensor,
    b_scales_block: &DenseTensor,
    m: usize,
    n: usize,
    k: usize,
    out_dtype: ScalarDType,
    scale_mode: synop_hal::CublasLtScaleMode,
) -> ComputeResult<DenseTensor> {
    let block = match scale_mode {
        synop_hal::CublasLtScaleMode::Vec16Ue4m3 => 16usize,
        synop_hal::CublasLtScaleMode::Vec32Ue8m0 => 32usize,
        _ => {
            return Err(ComputeError::InvalidArgument(
                "cuda_nvfp4_tensorcore_gemm_raw requires Vec16Ue4m3 or Vec32Ue8m0 scale mode",
            ));
        }
    };
    if m == 0 || n == 0 || k == 0 || (m % 16 != 0) || (n % 16 != 0) || (k % block != 0) {
        return Err(ComputeError::InvalidArgument(
            "cuda_nvfp4_tensorcore_gemm_raw requires non-empty M,N multiples of 16 and K multiple of scale block",
        ));
    }
    let dev = ctx.device_handle();
    if a_fp4_packed.buffer().device() != dev
        || b_fp4_packed_t.buffer().device() != dev
        || a_scales_block.buffer().device() != dev
        || b_scales_block.buffer().device() != dev
    {
        return Err(ComputeError::InvalidArgument(
            "cuda_nvfp4_tensorcore_gemm_raw requires all tensors on the same device",
        ));
    }
    if a_fp4_packed.buffer().byte_len() < m * (k / 2)
        || b_fp4_packed_t.buffer().byte_len() < n * (k / 2)
        || a_scales_block.buffer().byte_len() < m * (k / block)
        || b_scales_block.buffer().byte_len() < n * (k / block)
    {
        return Err(ComputeError::InvalidArgument(
            "cuda_nvfp4_tensorcore_gemm_raw packed data or scale buffer too small for M,N,K",
        ));
    }
    // Hopper (SM90) / Ada (SM89) / Ampere (SM80) lack hardware FP4 Tensor Cores:
    // dequantize FP4 blocks directly on GPU -> BF16 and execute cuBLASLt BF16 Tensor Core GEMM!
    let sm_arch = ctx.device().capabilities().arch_profile().sm_arch;
    if sm_arch < 100 {
        let is_ue8m0 = u64::from(matches!(scale_mode, synop_hal::CublasLtScaleMode::Vec32Ue8m0));
        let kern = compile_dt_fn(ctx, "synop_dequant_fp4_to_bf16")?;
        let a_bf16 = DenseTensor::allocate(ctx, &[m as i64, k as i64], ScalarDType::BF16)?;
        let b_bf16 = DenseTensor::allocate(ctx, &[n as i64, k as i64], ScalarDType::BF16)?;
        let a_pairs = m * (k / 2);
        let b_pairs = n * (k / 2);
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(a_pairs.div_ceil(256) as u32, 256),
                &[a_fp4_packed.buffer(), a_scales_block.buffer(), a_bf16.buffer()],
                &[m as u64, k as u64, block as u64, is_ue8m0],
            ),
            &ctx.exec_ctx(),
        )?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d(b_pairs.div_ceil(256) as u32, 256),
                &[b_fp4_packed_t.buffer(), b_scales_block.buffer(), b_bf16.buffer()],
                &[n as u64, k as u64, block as u64, is_ue8m0],
            ),
            &ctx.exec_ctx(),
        )?;
        let out_bf16 = crate::ops::matmul_ex(ctx, &a_bf16, &b_bf16, false, true)?;
        return if out_dtype == ScalarDType::BF16 {
            Ok(out_bf16)
        } else {
            out_bf16.cast(ctx, out_dtype)
        };
    }
    let blas = ctx
        .cuda_blas()
        .ok_or(ComputeError::InvalidArgument("cuBLASLt unavailable on CUDA context"))?;
    let out = DenseTensor::allocate(ctx, &[m as i64, n as i64], out_dtype)?;
    blas.gemm_row_major_fp4(
        ctx.stream().as_ref(),
        m,
        n,
        k,
        out_dtype,
        scale_mode,
        1.0,
        a_fp4_packed.buffer(),
        b_fp4_packed_t.buffer(),
        0.0,
        out.buffer(),
        a_scales_block.buffer(),
        b_scales_block.buffer(),
    )?;
    Ok(out)
}
