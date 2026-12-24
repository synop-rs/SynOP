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

pub(crate) fn compile_seq_fn_pub(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    compile_seq_fn(ctx, entry)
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

    // Fast 0-copy Tensor Core Prefill path: cuBLASLt beta=1.0 in-place accumulate + in-place softmax!
    if s_q >= 32 && s_kv <= 4096 {
        if let Some(blas) = ctx.blas_epilogue_service() {
            let m = h * s_q;
            let s_mat = DenseTensor::allocate(ctx, &[b as i64, m as i64, s_kv as i64], q_nope.dtype())?;
            let out = DenseTensor::allocate(ctx, &[b as i64, m as i64, d_c as i64], q_nope.dtype())?;
            let dt = q_nope.dtype();
            let allow_tf32 = ctx.allow_tf32();
            // 1. S = scale * (Q_nope @ C_kv^T)
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                b,
                m,
                s_kv,
                d_c,
                dt,
                dt,
                dt,
                false,
                true,
                allow_tf32,
                scale,
                q_nope.buffer(),
                m * d_c,
                c_kv.buffer(),
                s_kv * d_c,
                0.0,
                s_mat.buffer(),
                m * s_kv,
            )?;
            // 2. S += scale * (Q_pe @ K_pe^T)  [beta = 1.0 in-place accumulate -> 0 copy, 0 extra scratch!]
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                b,
                m,
                s_kv,
                d_r,
                dt,
                dt,
                dt,
                false,
                true,
                allow_tf32,
                scale,
                q_pe.buffer(),
                m * d_r,
                k_pe.buffer(),
                s_kv * d_r,
                1.0,
                s_mat.buffer(),
                m * s_kv,
            )?;
            // 3. In-place causal softmax (scale already applied by cuBLASLt -> scale = 1.0)
            let q_rows = (b * m) as u64;
            let kern_sm = compile_seq_fn(ctx, "synop_mla_scale_masked_softmax_inplace")?;
            let scalars = [
                q_rows,
                s_q as u64,
                s_kv as u64,
                u64::from(is_causal),
                1.0f32.to_bits() as u64,
                dt_code,
            ];
            ctx.device().launch(
                ctx.stream().as_ref(),
                kern_sm.as_ref(),
                &KernelArgs::new(LaunchGrid::new_1d(q_rows as u32, 256), &[s_mat.buffer()], &scalars),
                &ctx.exec_ctx(),
            )?;
            // 4. O = P @ C_kv
            blas.gemm_strided_batched(
                ctx.stream().as_ref(),
                b,
                m,
                d_c,
                s_kv,
                dt,
                dt,
                dt,
                false,
                false,
                allow_tf32,
                1.0,
                s_mat.buffer(),
                m * s_kv,
                c_kv.buffer(),
                s_kv * d_c,
                0.0,
                out.buffer(),
                m * d_c,
            )?;
            return out.reshape(&[b as i64, h as i64, s_q as i64, d_c as i64]);
        }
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

#[allow(clippy::too_many_arguments)]
pub fn cuda_gdp_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
    init_state: Option<&DenseTensor>,
    out: &DenseTensor,
    final_state: &DenseTensor,
) -> ComputeResult<()> {
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    if q.rank() != 4 || k.rank() != 5 || v.rank() != 5 {
        return Err(ComputeError::InvalidArgument("gdp_fwd expects Q [B,H,T,DK] and K/V [B,H,T,NH,D]"));
    }
    let (b, h, t, dk) = (qd[0], qd[1], qd[2], qd[3]);
    let nh = kd[3];
    let dv = vd[4];
    if dk > 128 {
        return Err(ComputeError::InvalidArgument("gdp_fwd CUDA kernel supports DK <= 128"));
    }
    let is_ch_alpha = u64::from(alpha.rank() == 4);
    let dt_code = seq_dtype_code(q.dtype())?;
    let kern = compile_seq_fn(ctx, "synop_gdp_fwd")?;
    let bufs: [&dyn DeviceBuffer; 8] = [
        q.buffer(),
        k.buffer(),
        v.buffer(),
        alpha.buffer(),
        beta.buffer(),
        init_state.map_or(final_state.buffer(), |s| s.buffer()),
        out.buffer(),
        final_state.buffer(),
    ];
    let scalars = [
        (b * h) as u64,
        t as u64,
        nh as u64,
        dk as u64,
        dv as u64,
        is_ch_alpha,
        u64::from(init_state.is_some()),
        dt_code,
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, dv.div_ceil(4) as u32, 1];
    grid.block = [32, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

pub fn cuda_gla_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    g: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let (b, h, t, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let dv = v.dims()[3];
    let bh = b * h;
    let dt = q.dtype();
    let dt_code = seq_dtype_code(dt)?;
    let s_hist = DenseTensor::allocate(ctx, &[bh as i64, dv as i64, t as i64, dk as i64], ScalarDType::F32)?;
    let dq = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64, dk as i64], ScalarDType::F32)?;
    let dk_t = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64, dk as i64], ScalarDType::F32)?;
    let dv_t = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64, dv as i64], dt)?;
    let dg = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64, dk as i64], ScalarDType::F32)?;

    let kern = compile_seq_fn(ctx, "synop_gla_bwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, dv as u32, 1];
    grid.block = [32, 1, 1];
    let bufs: [&dyn DeviceBuffer; 10] = [
        q.buffer(), k.buffer(), v.buffer(), g.buffer(), grad_out.buffer(),
        s_hist.buffer(), dq.buffer(), dk_t.buffer(), dv_t.buffer(), dg.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[bh as u64, t as u64, dk as u64, dv as u64, dt_code]),
        &ctx.exec_ctx(),
    )?;
    let to_dt = |x: DenseTensor| if dt == ScalarDType::F32 { Ok(x) } else { x.cast(ctx, dt) };
    Ok((to_dt(dq)?, to_dt(dk_t)?, dv_t, to_dt(dg)?))
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_gated_deltanet_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    alpha: &DenseTensor,
    beta: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor)> {
    let (b, h, t, dk) = (q.dims()[0], q.dims()[1], q.dims()[2], q.dims()[3]);
    let dv = v.dims()[3];
    let bh = b * h;
    let dt = q.dtype();
    let dt_code = seq_dtype_code(dt)?;
    let s_hist = DenseTensor::allocate(ctx, &[bh as i64, dv as i64, t as i64, dk as i64], ScalarDType::F32)?;
    let dq = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64, dk as i64], ScalarDType::F32)?;
    let dk_t = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64, dk as i64], ScalarDType::F32)?;
    let dv_t = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64, dv as i64], dt)?;
    let da = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64], ScalarDType::F32)?;
    let db = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64], ScalarDType::F32)?;

    let kern = compile_seq_fn(ctx, "synop_gated_deltanet_bwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, dv as u32, 1];
    grid.block = [32, 1, 1];
    let bufs: [&dyn DeviceBuffer; 12] = [
        q.buffer(), k.buffer(), v.buffer(), alpha.buffer(), beta.buffer(), grad_out.buffer(),
        s_hist.buffer(), dq.buffer(), dk_t.buffer(), dv_t.buffer(), da.buffer(), db.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[bh as u64, t as u64, dk as u64, dv as u64, dt_code]),
        &ctx.exec_ctx(),
    )?;
    let to_dt = |x: DenseTensor| if dt == ScalarDType::F32 { Ok(x) } else { x.cast(ctx, dt) };
    Ok((to_dt(dq)?, to_dt(dk_t)?, dv_t, to_dt(da)?, to_dt(db)?))
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_mamba2_ssd_bwd(
    ctx: &ComputeContext,
    grad_out: &DenseTensor,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_vec: Option<&DenseTensor>,
) -> ComputeResult<(DenseTensor, DenseTensor, DenseTensor, DenseTensor, DenseTensor, Option<DenseTensor>)> {
    let (b, h, t, p) = (x.dims()[0], x.dims()[1], x.dims()[2], x.dims()[3]);
    let (g, n) = (b_in.dims()[1], b_in.dims()[3]);
    let bh = b * h;
    let dt = x.dtype();
    let dt_code = seq_dtype_code(dt)?;
    let s_hist = DenseTensor::allocate(ctx, &[bh as i64, p as i64, t as i64, n as i64], ScalarDType::F32)?;
    let dx = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64, p as i64], dt)?;
    let ddt = DenseTensor::zeros(ctx, &[b as i64, h as i64, t as i64], ScalarDType::F32)?;
    let da = DenseTensor::zeros(ctx, &[h as i64], ScalarDType::F32)?;
    let db = DenseTensor::zeros(ctx, &[b as i64, g as i64, t as i64, n as i64], ScalarDType::F32)?;
    let dc = DenseTensor::zeros(ctx, &[b as i64, g as i64, t as i64, n as i64], ScalarDType::F32)?;
    let dd = if d_vec.is_some() { Some(DenseTensor::zeros(ctx, &[h as i64], ScalarDType::F32)?) } else { None };

    let kern = compile_seq_fn(ctx, "synop_mamba2_ssd_bwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [bh as u32, p as u32, 1];
    grid.block = [32, 1, 1];
    let bufs: [&dyn DeviceBuffer; 14] = [
        x.buffer(), dt_in.buffer(), a_vec.buffer(), b_in.buffer(), c_in.buffer(),
        d_vec.map_or(a_vec.buffer(), |d| d.buffer()), grad_out.buffer(),
        s_hist.buffer(), dx.buffer(), ddt.buffer(), da.buffer(), db.buffer(), dc.buffer(),
        dd.as_ref().map_or(da.buffer(), |d| d.buffer()),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &[b as u64, h as u64, g as u64, t as u64, p as u64, n as u64, u64::from(d_vec.is_some()), dt_code]),
        &ctx.exec_ctx(),
    )?;
    let to_dt = |t_in: DenseTensor| if dt == ScalarDType::F32 { Ok(t_in) } else { t_in.cast(ctx, dt) };
    Ok((dx, to_dt(ddt)?, da, to_dt(db)?, to_dt(dc)?, dd))
}
