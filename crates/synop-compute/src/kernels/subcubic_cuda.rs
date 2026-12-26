//! CUDA NVRTC Launchers for CUTLASS 3.x CuTe-Swizzled EVT GEMM & SubCubic-LLM (`arXiv:2612.40290`).

use std::sync::OnceLock;

use synop_hal::{DeviceBuffer, KernelArgs, LaunchGrid};

use crate::cute::SwizzleAtom;
use crate::evt::FastCudaEvtSpec;
use crate::kernels::cuda_common::{compile_cuda_with_common, launch_1d, launch_grid};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Self-contained SubCubic-LLM & CuTe-Swizzled EVT GEMM CUDA source.
pub const SUBCUBIC_SW_CUDA_SRC: &str = include_str!("shaders/subcubic_sw.cu");

fn compile_subcubic_fn(
    ctx: &ComputeContext,
    entry: &'static str,
) -> ComputeResult<std::sync::Arc<dyn synop_hal::CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &FULL_SRC, SUBCUBIC_SW_CUDA_SRC, entry)
}

/// Launches `synop_subcubic_k1_input_sums_f32` to fuse A-side quadrant extraction, optional
/// row/K permutation, Winograd sums `S0..S3`, and low-precision rounding in one pass.
#[allow(clippy::too_many_arguments)]
pub fn cuda_subcubic_k1_input_sums_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    row_perm: Option<&DenseTensor>,
    k_perm: Option<&DenseTensor>,
    a00: &mut DenseTensor,
    a01: &mut DenseTensor,
    a11: &mut DenseTensor,
    s0: &mut DenseTensor,
    s1: &mut DenseTensor,
    s2: &mut DenseTensor,
    s3: &mut DenseTensor,
    m: usize,
    k: usize,
    half_m: usize,
    half_k: usize,
    precision_mode: u64,
    inv_scale: f32,
) -> ComputeResult<()> {
    let kern = compile_subcubic_fn(ctx, "synop_subcubic_k1_input_sums_f32")?;
    let dummy_row = row_perm.map_or(a.buffer(), |t| t.buffer());
    let dummy_k = k_perm.map_or(a.buffer(), |t| t.buffer());
    let bufs: [&dyn DeviceBuffer; 10] = [
        a.buffer(),
        dummy_row,
        dummy_k,
        a00.buffer(),
        a01.buffer(),
        a11.buffer(),
        s0.buffer(),
        s1.buffer(),
        s2.buffer(),
        s3.buffer(),
    ];
    let scalars = [
        m as u64,
        k as u64,
        half_m as u64,
        half_k as u64,
        u64::from(row_perm.is_some()),
        u64::from(k_perm.is_some()),
        precision_mode,
        inv_scale.to_bits() as u64,
    ];
    let total = (half_m as u64) * (half_k as u64);
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

/// Launches `synop_subcubic_w_input_sums_f32` to fuse B-side quadrant extraction, optional
/// K/col permutation, Winograd sums `T0..T3`, and low-precision rounding in one pass.
#[allow(clippy::too_many_arguments)]
pub fn cuda_subcubic_w_input_sums_f32(
    ctx: &ComputeContext,
    b: &DenseTensor,
    k_perm: Option<&DenseTensor>,
    col_perm: Option<&DenseTensor>,
    b00: &mut DenseTensor,
    b10: &mut DenseTensor,
    b11: &mut DenseTensor,
    t0: &mut DenseTensor,
    t1: &mut DenseTensor,
    t2: &mut DenseTensor,
    t3: &mut DenseTensor,
    k: usize,
    n: usize,
    half_k: usize,
    half_n: usize,
    precision_mode: u64,
    inv_scale: f32,
) -> ComputeResult<()> {
    let kern = compile_subcubic_fn(ctx, "synop_subcubic_w_input_sums_f32")?;
    let dummy_k = k_perm.map_or(b.buffer(), |t| t.buffer());
    let dummy_col = col_perm.map_or(b.buffer(), |t| t.buffer());
    let bufs: [&dyn DeviceBuffer; 10] = [
        b.buffer(),
        dummy_k,
        dummy_col,
        b00.buffer(),
        b10.buffer(),
        b11.buffer(),
        t0.buffer(),
        t1.buffer(),
        t2.buffer(),
        t3.buffer(),
    ];
    let scalars = [
        k as u64,
        n as u64,
        half_k as u64,
        half_n as u64,
        u64::from(k_perm.is_some()),
        u64::from(col_perm.is_some()),
        precision_mode,
        inv_scale.to_bits() as u64,
    ];
    let total = (half_k as u64) * (half_n as u64);
    launch_1d(ctx, &kern, total, 256, &bufs, &scalars)
}

/// Launches `synop_subcubic_k4_output_combine_evt_f32` for fused Winograd `C00..C11` output
/// assembly with optional CuTe `SwizzleAtom` SMEM staging, BF16 output rounding, activation,
/// and register-fused `SwiGluInterleaved`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_subcubic_k4_output_combine_evt_f32(
    ctx: &ComputeContext,
    m_prods: [&DenseTensor; 7],
    row_perm: Option<&DenseTensor>,
    col_perm: Option<&DenseTensor>,
    out: &mut DenseTensor,
    m: usize,
    n: usize,
    half_m: usize,
    half_n: usize,
    act_kind: u64,
    round_bf16: bool,
    swiglu_interleaved: bool,
    swizzle: SwizzleAtom,
) -> ComputeResult<()> {
    let kern = compile_subcubic_fn(ctx, "synop_subcubic_k4_output_combine_evt_f32")?;
    let dummy_row = row_perm.map_or(m_prods[0].buffer(), |t| t.buffer());
    let dummy_col = col_perm.map_or(m_prods[0].buffer(), |t| t.buffer());
    let bufs: [&dyn DeviceBuffer; 10] = [
        m_prods[0].buffer(),
        m_prods[1].buffer(),
        m_prods[2].buffer(),
        m_prods[3].buffer(),
        m_prods[4].buffer(),
        m_prods[5].buffer(),
        m_prods[6].buffer(),
        dummy_row,
        dummy_col,
        out.buffer(),
    ];
    let scalars = [
        m as u64,
        n as u64,
        half_m as u64,
        half_n as u64,
        u64::from(row_perm.is_some()),
        u64::from(col_perm.is_some()),
        act_kind,
        u64::from(round_bf16),
        u64::from(swiglu_interleaved),
        swizzle.b_bits as u64,
        swizzle.m_base as u64,
        swizzle.s_shift as u64,
    ];
    let eff_cols = if swiglu_interleaved { half_n / 2 } else { half_n };
    let grid_x = eff_cols.div_ceil(16).max(1) as u32;
    let grid_y = half_m.div_ceil(16).max(1) as u32;
    let grid = LaunchGrid::new_3d([grid_x, grid_y, 1], [16, 16, 1], 0);
    launch_grid(ctx, &kern, grid, &bufs, &scalars)
}

/// Launches `synop_evt_tiled_gemm_f32` (CuTe-swizzled 16×16 SMEM tiled GEMM + fused EVT epilogue).
pub(crate) fn cuda_evt_tiled_gemm_f32(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    transpose_b: bool,
    aux_tensors: &[&DenseTensor],
    spec: FastCudaEvtSpec,
    out: &mut DenseTensor,
) -> ComputeResult<()> {
    let m = a.dims()[0];
    let k = a.dims()[1];
    let n = if transpose_b { b.dims()[0] } else { b.dims()[1] };

    let bias_buf = match spec.bias_slot {
        Some(slot) => aux_tensors
            .get(slot)
            .ok_or(ComputeError::InvalidArgument("cuda_evt_tiled_gemm_f32 missing bias slot"))?
            .buffer(),
        None => a.buffer(),
    };
    let res_buf = match spec.residual_slot {
        Some(slot) => aux_tensors
            .get(slot)
            .ok_or(ComputeError::InvalidArgument("cuda_evt_tiled_gemm_f32 missing residual slot"))?
            .buffer(),
        None => a.buffer(),
    };

    let kern = compile_subcubic_fn(ctx, "synop_evt_tiled_gemm_f32")?;
    let bufs: [&dyn DeviceBuffer; 5] = [
        a.buffer(),
        b.buffer(),
        bias_buf,
        res_buf,
        out.buffer(),
    ];
    let scalars = [
        m as u64,
        n as u64,
        k as u64,
        u64::from(transpose_b),
        u64::from(spec.bias_slot.is_some()),
        u64::from(spec.residual_slot.is_some()),
        spec.alpha.to_bits() as u64,
        spec.beta.to_bits() as u64,
        spec.act_kind,
        u64::from(spec.swiglu_interleaved),
        spec.out_quant_mode,
        spec.inv_scale.to_bits() as u64,
    ];
    let grid_x = n.div_ceil(16).max(1) as u32;
    let grid_y = m.div_ceil(16).max(1) as u32;
    let args = KernelArgs::new(
        LaunchGrid::new_3d([grid_x, grid_y, 1], [16, 16, 1], 0),
        &bufs,
        &scalars,
    );
    ctx.device()
        .launch(ctx.stream().as_ref(), kern.as_ref(), &args, &ctx.exec_ctx())?;
    Ok(())
}
