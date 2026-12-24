//! CUDA launchers for Next-Generation Sequence Architecture kernels:
//! - Unified Gated Delta Family (`GLA`, `GatedDeltaNet`, `KDA`, `ComplexKDA`, `SolarDelta`, `Muir`)
//! - `Mamba-2 SSD` (Structured State-Space Duality)
//! - `MLA` (DeepSeek Multi-Head Latent Attention, dense absorbed prefill/training)

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const SEQ_ARCH_CUDA_BODY: &str = include_str!("shaders/seq_arch.cu");

/// Architectural variant selector for the unified Gated Delta recurrence kernel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum DeltaSeqMode {
    Gla = 0,
    GatedDeltaNet = 1,
    KimiDelta = 2,
    ComplexKda = 3,
    SolarDelta = 4,
    Muir = 5,
}

fn compile_seq_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    let src = FULL_SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{SEQ_ARCH_CUDA_BODY}"));
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, src.as_bytes())
}

#[inline]
fn seq_dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        _ => Err(ComputeError::InvalidArgument(
            "seq_arch CUDA kernel supports F32, BF16, and F16",
        )),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_delta_seq_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta_erase: Option<&DenseTensor>,
    beta_write: Option<&DenseTensor>,
    readout: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
    out: &DenseTensor,
    final_state: &DenseTensor,
    mode: DeltaSeqMode,
    group_size: usize,
) -> ComputeResult<()> {
    let qd = q.dims();
    let vd = v.dims();
    if q.rank() != 4 || v.rank() != 4 {
        return Err(ComputeError::InvalidArgument("delta_seq_fwd expects 4D [B, H, T, D] tensors"));
    }
    let (b, h, t, dk) = (qd[0], qd[1], qd[2], qd[3]);
    let dv = vd[3];
    if dk > 256 {
        return Err(ComputeError::InvalidArgument("delta_seq_fwd CUDA kernel supports dk <= 256"));
    }
    let dt_code = seq_dtype_code(q.dtype())?;
    let dummy = q.buffer();
    let bufs: [&dyn DeviceBuffer; 10] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        alpha.buffer(),
        beta_erase.map_or(dummy, |x| x.buffer()),
        beta_write.map_or(dummy, |x| x.buffer()),
        readout.map_or(dummy, |x| x.buffer()),
        init_state.map_or(final_state.buffer(), |x| x.buffer()),
        out.buffer(),
        final_state.buffer(),
    ];
    let scalars = [
        (b * h) as u64,
        t as u64,
        dk as u64,
        dv as u64,
        mode as u64,
        group_size.max(1) as u64,
        u64::from(init_state.is_some()),
        dt_code,
    ];
    let (entry, block_y) = if dk <= 128 {
        ("synop_delta_seq_fwd_fast", 1u32)
    } else {
        ("synop_delta_seq_fwd", 4u32)
    };
    let kern = compile_seq_fn(ctx, entry)?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, dv.div_ceil(4) as u32, 1];
    grid.block = [32, block_y, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_mamba2_ssd_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_vec: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
    out: &DenseTensor,
    final_state: &DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let bd = b_in.dims();
    if x.rank() != 4 || b_in.rank() != 4 {
        return Err(ComputeError::InvalidArgument("mamba2_ssd_fwd expects 4D X [B,H,T,P] and B/C [B,G,T,N]"));
    }
    let (b, h, t, p) = (xd[0], xd[1], xd[2], xd[3]);
    let (g, n) = (bd[1], bd[3]);
    if n > 128 || g == 0 || h % g != 0 {
        return Err(ComputeError::InvalidArgument("mamba2_ssd_fwd requires N <= 128 and H % G == 0"));
    }
    let dt_code = seq_dtype_code(x.dtype())?;
    let kern = compile_seq_fn(ctx, "synop_mamba2_ssd_fwd")?;

    let bufs: [&dyn DeviceBuffer; 9] = [
        x.buffer(),
        dt_in.buffer(),
        a_vec.buffer(),
        b_in.buffer(),
        c_in.buffer(),
        d_vec.map_or(a_vec.buffer(), |d| d.buffer()),
        init_state.map_or(final_state.buffer(), |s| s.buffer()),
        out.buffer(),
        final_state.buffer(),
    ];
    let scalars = [
        b as u64,
        h as u64,
        g as u64,
        t as u64,
        p as u64,
        n as u64,
        u64::from(d_vec.is_some()),
        u64::from(init_state.is_some()),
        dt_code,
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, p.div_ceil(4) as u32, 1];
    grid.block = [32, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_mla_dense_fwd(
    ctx: &ComputeContext,
    q_nope: &DenseTensor,
    q_pe: &DenseTensor,
    c_kv: &DenseTensor,
    k_pe: &DenseTensor,
    is_causal: bool,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qnd = q_nope.dims();
    let qpd = q_pe.dims();
    let ckvd = c_kv.dims();
    if q_nope.rank() != 4 || q_pe.rank() != 4 || c_kv.rank() != 3 {
        return Err(ComputeError::InvalidArgument("mla_dense_fwd expects q_nope/q_pe 4D and c_kv/k_pe 3D"));
    }
    let (b, h, s_q, d_c) = (qnd[0], qnd[1], qnd[2], qnd[3]);
    let s_kv = ckvd[1];
    let d_r = qpd[3];
    let dt_code = seq_dtype_code(q_nope.dtype())?;

    // Fast 1-GEMM Tensor Core Prefill path: Q_cat @ K_cat^T + in-place masked softmax + P @ c_kv!
    if s_q >= 32 && s_kv <= 4096 {
        let d_tot = d_c + d_r;
        let elem_u16: u64 = if q_nope.dtype() == ScalarDType::F32 { 2 } else { 1 };
        let q_cat = DenseTensor::allocate(ctx, &[b as i64, (h * s_q) as i64, d_tot as i64], q_nope.dtype())?;
        let k_cat = DenseTensor::allocate(ctx, &[b as i64, s_kv as i64, d_tot as i64], q_nope.dtype())?;
        let kern_cat = compile_seq_fn(ctx, "synop_mla_concat_last")?;
        let q_rows = (b * h * s_q) as u64;
        let k_rows = (b * s_kv) as u64;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_cat.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((q_rows * (d_tot as u64) * elem_u16).div_ceil(256) as u32, 256),
                &[q_nope.buffer(), q_pe.buffer(), q_cat.buffer()],
                &[q_rows, d_c as u64, d_r as u64, elem_u16],
            ),
            &ctx.exec_ctx(),
        )?;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_cat.as_ref(),
            &KernelArgs::new(
                LaunchGrid::new_1d((k_rows * (d_tot as u64) * elem_u16).div_ceil(256) as u32, 256),
                &[c_kv.buffer(), k_pe.buffer(), k_cat.buffer()],
                &[k_rows, d_c as u64, d_r as u64, elem_u16],
            ),
            &ctx.exec_ctx(),
        )?;
        let s_mat = crate::ops::matmul_ex(ctx, &q_cat, &k_cat, false, true)?;
        let kern_sm = compile_seq_fn(ctx, "synop_mla_scale_masked_softmax_inplace")?;
        let scalars = [
            q_rows,
            s_q as u64,
            s_kv as u64,
            u64::from(is_causal),
            scale.to_bits() as u64,
            dt_code,
        ];
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern_sm.as_ref(),
            &KernelArgs::new(LaunchGrid::new_1d(q_rows as u32, 256), &[s_mat.buffer()], &scalars),
            &ctx.exec_ctx(),
        )?;
        let out_3d = crate::ops::matmul_ex(ctx, &s_mat, c_kv, false, false)?;
        return out_3d.reshape(&[b as i64, h as i64, s_q as i64, d_c as i64]);
    }

    if d_c > 512 || d_r > 128 {
        return Err(ComputeError::InvalidArgument("mla_dense_fwd CUDA kernel supports d_c <= 512, d_r <= 128"));
    }
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d_c as i64], q_nope.dtype())?;
    let kern = compile_seq_fn(ctx, "synop_mla_dense_fwd")?;

    let bufs: [&dyn DeviceBuffer; 5] = [
        q_nope.buffer(),
        q_pe.buffer(),
        c_kv.buffer(),
        k_pe.buffer(),
        out.buffer(),
    ];
    let scalars = [
        b as u64,
        h as u64,
        s_q as u64,
        s_kv as u64,
        d_c as u64,
        d_r as u64,
        u64::from(is_causal),
        scale.to_bits() as u64,
        dt_code,
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, s_q.div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}
