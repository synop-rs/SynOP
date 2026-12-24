//! CUDA launchers for Classical & Next-Gen SSM Family (`Mamba-1 S6`, `Mamba-3`, `S4 cuFFT`, `LMU`)
//! and SynOP `FlexAttention` (Tensor Core cuBLASLt + fused score_mod/BlockMask).

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const SSM_FLEX_CUDA_BODY: &str = include_str!("shaders/ssm_flex.cu");

/// Built-in FlexAttention `score_mod` variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u64)]
pub enum FlexScoreMod {
    None = 0,
    Causal = 1,
    SlidingWindow = 2,
    Alibi = 3,
    Softcap = 4,
    CausalSoftcap = 5,
    SlidingWindowSoftcap = 6,
    DocumentMask = 7,
}

fn compile_ssm_flex_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    let src = FULL_SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{SSM_FLEX_CUDA_BODY}"));
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, src.as_bytes())
}

#[inline]
fn ssm_dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        _ => Err(ComputeError::InvalidArgument("ssm_flex CUDA kernel supports F32, BF16, F16")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_mamba1_s6_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    dt_in: &DenseTensor,
    a_mat: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    d_skip: Option<&DenseTensor>,
    z_gate: Option<&DenseTensor>,
    out: &DenseTensor,
) -> ComputeResult<()> {
    let ud = u.dims();
    let ad = a_mat.dims();
    let (b, t, d, n) = (ud[0], ud[1], ud[2], ad[1]);
    if n > 64 {
        return Err(ComputeError::InvalidArgument("mamba1_s6_fwd CUDA kernel supports N <= 64"));
    }
    let dt_code = ssm_dtype_code(u.dtype())?;
    let kern = compile_ssm_flex_fn(ctx, "synop_mamba1_s6_fwd")?;
    let bufs: [&dyn DeviceBuffer; 8] = [
        u.buffer(),
        dt_in.buffer(),
        a_mat.buffer(),
        b_in.buffer(),
        c_in.buffer(),
        d_skip.map_or(a_mat.buffer(), |x| x.buffer()),
        z_gate.map_or(u.buffer(), |x| x.buffer()),
        out.buffer(),
    ];
    let scalars = [
        b as u64,
        t as u64,
        d as u64,
        n as u64,
        u64::from(d_skip.is_some()),
        u64::from(z_gate.is_some()),
        dt_code,
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [b as u32, d.div_ceil(128) as u32, 1];
    grid.block = [128, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_mamba3_fwd(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dt_in: &DenseTensor,
    a_vec: &DenseTensor,
    b_in: &DenseTensor,
    c_in: &DenseTensor,
    theta: &DenseTensor,
    beta_trap: &DenseTensor,
    gamma_trap: &DenseTensor,
    d_vec: Option<&DenseTensor>,
    init_state: Option<&DenseTensor>,
    out: &DenseTensor,
    final_state: &DenseTensor,
) -> ComputeResult<()> {
    let xd = x.dims();
    let bd = b_in.dims();
    let (b, h, t, p, r) = (xd[0], xd[1], xd[2], xd[3], xd[4]);
    let (g, n) = (bd[1], bd[3]);
    if n > 128 || n % 2 != 0 || g == 0 || h % g != 0 {
        return Err(ComputeError::InvalidArgument("mamba3_fwd requires even N <= 128 and H % G == 0"));
    }
    let dt_code = ssm_dtype_code(x.dtype())?;
    let kern = compile_ssm_flex_fn(ctx, "synop_mamba3_fwd")?;
    let bufs: [&dyn DeviceBuffer; 12] = [
        x.buffer(),
        dt_in.buffer(),
        a_vec.buffer(),
        b_in.buffer(),
        c_in.buffer(),
        theta.buffer(),
        beta_trap.buffer(),
        gamma_trap.buffer(),
        d_vec.map_or(a_vec.buffer(), |v| v.buffer()),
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
        r as u64,
        u64::from(d_vec.is_some()),
        u64::from(init_state.is_some()),
        dt_code,
    ];
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, p as u32, 1];
    grid.block = [32, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(grid, &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

/// S4 Global Convolution via cuFFT (`O(T log T)`):
/// Generates impulse response `K[H, T]` on GPU, FFT-convolves with `u[B, H, T]` using cuFFT,
/// and optionally adds skip `D[H] * u`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_s4_fft_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    a_re: &DenseTensor,
    a_im: &DenseTensor,
    c_re: &DenseTensor,
    c_im: &DenseTensor,
    dt_vec: &DenseTensor,
    d_skip: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    let ud = u.dims();
    let ad = a_re.dims();
    let (b, h, t, n) = (ud[0], ud[1], ud[2], ad[1]);
    let dt_code = ssm_dtype_code(u.dtype())?;
    let fft_len = (2 * t).next_power_of_two();
    let f_bins = fft_len / 2 + 1;

    // 1. Generate K[H, T] on GPU and zero-pad to [H, fft_len]
    let k_t = DenseTensor::allocate(ctx, &[h as i64, t as i64], ScalarDType::F32)?;
    let kern_gen = compile_ssm_flex_fn(ctx, "synop_s4_kernel_gen")?;
    let gen_bufs: [&dyn DeviceBuffer; 6] = [
        a_re.buffer(),
        a_im.buffer(),
        c_re.buffer(),
        c_im.buffer(),
        dt_vec.buffer(),
        k_t.buffer(),
    ];
    let mut g1 = LaunchGrid::new_1d(1, 1);
    g1.grid = [h as u32, t.div_ceil(256) as u32, 1];
    g1.block = [256, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_gen.as_ref(),
        &KernelArgs::new(g1, &gen_bufs, &[h as u64, n as u64, t as u64]),
        &ctx.exec_ctx(),
    )?;

    let kern_pad = compile_ssm_flex_fn(ctx, "synop_s4_pad_to_fft")?;
    let u_pad = DenseTensor::allocate(ctx, &[(b * h) as i64, fft_len as i64], ScalarDType::F32)?;
    let k_pad = DenseTensor::allocate(ctx, &[h as i64, fft_len as i64], ScalarDType::F32)?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_pad.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(((b * h * fft_len) as u64).div_ceil(256) as u32, 256),
            &[u.buffer(), u_pad.buffer()],
            &[(b * h) as u64, t as u64, fft_len as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_pad.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(((h * fft_len) as u64).div_ceil(256) as u32, 256),
            &[k_t.buffer(), k_pad.buffer()],
            &[h as u64, t as u64, fft_len as u64, 0u64],
        ),
        &ctx.exec_ctx(),
    )?;

    // 2. cuFFT rfft_1d on u_pad and k_pad
    let u_fft = DenseTensor::allocate(ctx, &[(b * h) as i64, f_bins as i64, 2], ScalarDType::F32)?;
    let k_fft = DenseTensor::allocate(ctx, &[h as i64, f_bins as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_1d(ctx, &u_pad, &u_fft, b * h, fft_len)?;
    crate::kernels::fft_cuda::cuda_rfft_1d(ctx, &k_pad, &k_fft, h, fft_len)?;

    // 3. Spectral complex multiply
    let y_fft = DenseTensor::allocate(ctx, &[(b * h) as i64, f_bins as i64, 2], ScalarDType::F32)?;
    let kern_mul = compile_ssm_flex_fn(ctx, "synop_s4_spectral_mul")?;
    let total_bins = (b * h * f_bins) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_mul.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total_bins.div_ceil(256) as u32, 256),
            &[u_fft.buffer(), k_fft.buffer(), y_fft.buffer()],
            &[b as u64, h as u64, f_bins as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    // 4. cuFFT irfft_1d -> fused slice [:T] + skip D*u + typed store
    let y_full = DenseTensor::allocate(ctx, &[(b * h) as i64, fft_len as i64], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_irfft_1d(ctx, &y_fft, &y_full, b * h, fft_len)?;

    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, t as i64], u.dtype())?;
    let kern_sl = compile_ssm_flex_fn(ctx, "synop_s4_slice_skip")?;
    let total_out = (b * h * t) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_sl.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total_out.div_ceil(256) as u32, 256),
            &[
                y_full.buffer(),
                u.buffer(),
                d_skip.map_or(dt_vec.buffer(), |d| d.buffer()),
                out.buffer(),
            ],
            &[
                b as u64,
                h as u64,
                t as u64,
                fft_len as u64,
                u64::from(d_skip.is_some()),
                dt_code,
            ],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_lmu_fwd(
    ctx: &ComputeContext,
    u: &DenseTensor,
    a_bar: &DenseTensor,
    b_bar: &DenseTensor,
    m_out: &DenseTensor,
) -> ComputeResult<()> {
    let ud = u.dims();
    let ad = a_bar.dims();
    let (b, t, d, n) = (ud[0], ud[1], ud[2], ad[0]);
    if n > 128 {
        return Err(ComputeError::InvalidArgument("lmu_fwd CUDA kernel supports N <= 128"));
    }
    let kern = compile_ssm_flex_fn(ctx, "synop_lmu_fwd")?;
    let bufs: [&dyn DeviceBuffer; 4] = [u.buffer(), a_bar.buffer(), b_bar.buffer(), m_out.buffer()];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((b * d) as u32, 32),
            &bufs,
            &[b as u64, t as u64, d as u64, n as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(())
}

/// FlexAttention CUDA forward:
/// - Pure `None` / `Causal` without `block_mask` dispatches directly to FA2 Tensor Core kernel!
/// - `SlidingWindow` / `ALiBi` / `Softcap` / `DocumentMask` / `BlockMask` runs cuBLASLt Tensor Core
///   Batched GEMM + fused 1-pass `synop_flex_score_mod_softmax` + cuBLASLt Batched GEMM!
#[allow(clippy::too_many_arguments)]
pub fn cuda_flex_attention_fwd(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    score_mod: FlexScoreMod,
    window_size: usize,
    scale: f32,
    softcap: f32,
    alibi_slopes: Option<&DenseTensor>,
    doc_ids: Option<&DenseTensor>,
    block_mask: Option<&DenseTensor>,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    let kd = k.dims();
    let vd = v.dims();
    let (b, h, s_q, d) = (qd[0], qd[1], qd[2], qd[3]);
    let s_kv = kd[2];
    let dv = vd[3];

    // Fast path 1: standard None/Causal without block_mask -> built-in FA2 Tensor Core kernel!
    if matches!(score_mod, FlexScoreMod::None | FlexScoreMod::Causal)
        && block_mask.is_none()
        && d == dv
        && (scale - 1.0 / (d as f32).sqrt()).abs() < 1e-6
    {
        let (out, _lse) = crate::ops::sdpa_cached(ctx, q, k, v, s_kv, score_mod == FlexScoreMod::Causal)?;
        return Ok(out);
    }

    // Fast path 2: Fused FA2 Warp-MMA FlexAttention (0-byte HBM score scratch + SlidingWindow tile-skip!)
    if block_mask.is_none()
        && d == dv
        && (d == 64 || d == 128)
        && matches!(q.dtype(), ScalarDType::BF16 | ScalarDType::F16)
    {
        let entry = match (q.dtype(), d) {
            (ScalarDType::BF16, 64) => "synop_fa2_flex_bf16_d64_fwd",
            (ScalarDType::BF16, 128) => "synop_fa2_flex_bf16_d128_fwd",
            (ScalarDType::F16, 64) => "synop_fa2_flex_f16_d64_fwd",
            _ => "synop_fa2_flex_f16_d128_fwd",
        };
        let kern = ctx.get_or_compile_source(
            entry,
            entry,
            KernelSpec::FMT_CUDA_NVRTC_SRC,
            crate::kernels::cuda::cuda_src::l1_kernel_source_for(entry),
        )?;
        let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s_q as i64, d as i64], q.dtype())?;
        let is_causal = !matches!(score_mod, FlexScoreMod::None | FlexScoreMod::Softcap);
        let dummy = q.buffer();
        let bufs: [&dyn DeviceBuffer; 6] = [
            q.buffer(),
            k.buffer(),
            v.buffer(),
            out.buffer(),
            alibi_slopes.map_or(dummy, |x| x.buffer()),
            doc_ids.map_or(dummy, |x| x.buffer()),
        ];
        let scalars = [
            b as u64,
            h as u64,
            k.dims()[1] as u64,
            s_q as u64,
            s_kv as u64,
            s_kv as u64,
            u64::from(is_causal),
            scale.to_bits() as u64,
            score_mod as u64,
            window_size as u64,
            softcap.to_bits() as u64,
        ];
        let d_pad = d + 8;
        let smem_bytes = (4 * 32 * d_pad * 2) as u32; // 2-stage K + 2-stage V double buffering
        let mut grid = LaunchGrid::new_1d(1, 1);
        grid.grid = [s_q.div_ceil(64) as u32, (b * h) as u32, 1];
        grid.block = [128, 1, 1];
        grid.shared_mem_bytes = smem_bytes;
        ctx.device().launch(
            ctx.stream().as_ref(),
            kern.as_ref(),
            &KernelArgs::new(grid, &bufs, &scalars),
            &ctx.exec_ctx(),
        )?;
        return Ok(out);
    }

    let dt_code = ssm_dtype_code(q.dtype())?;
    let bh = b * h;
    let q_3d = q.reshape(&[bh as i64, s_q as i64, d as i64])?;
    let k_3d = k.reshape(&[bh as i64, s_kv as i64, d as i64])?;
    let v_3d = v.reshape(&[bh as i64, s_kv as i64, dv as i64])?;

    let s_mat = crate::ops::matmul_ex(ctx, &q_3d, &k_3d, false, true)?;
    let p_mat = DenseTensor::allocate(ctx, &[bh as i64, s_q as i64, s_kv as i64], q.dtype())?;

    let kern = compile_ssm_flex_fn(ctx, "synop_flex_score_mod_softmax")?;
    let dummy = s_mat.buffer();
    let bufs: [&dyn DeviceBuffer; 5] = [
        s_mat.buffer(),
        p_mat.buffer(),
        alibi_slopes.map_or(dummy, |x| x.buffer()),
        doc_ids.map_or(dummy, |x| x.buffer()),
        block_mask.map_or(dummy, |x| x.buffer()),
    ];
    let total_rows = (bh * s_q) as u64;
    let scalars = [
        b as u64,
        h as u64,
        s_q as u64,
        s_kv as u64,
        score_mod as u64,
        window_size as u64,
        scale.to_bits() as u64,
        softcap.to_bits() as u64,
        u64::from(block_mask.is_some()),
        dt_code,
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(total_rows as u32, 256), &bufs, &scalars),
        &ctx.exec_ctx(),
    )?;

    let out_3d = crate::ops::matmul_ex(ctx, &p_mat, &v_3d, false, false)?;
    out_3d.reshape(&[b as i64, h as i64, s_q as i64, dv as i64])
}
