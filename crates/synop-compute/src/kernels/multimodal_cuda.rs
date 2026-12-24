//! CUDA launchers for Multimodal GPU Kernels:
//! - Vision / Video: `adaln_zero`, `mrope_3d`, `natten_2d`
//! - Audio / Tokenizers: `stft_log_mel` (via cuFFT + cuBLASLt), `rvq_quantize`, `fsq_quantize`
//! - 3D / GNN: `knn_3d`, `scatter_add`

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, DeviceBuffer, KernelArgs, KernelSpec, LaunchGrid};

use crate::kernels::cuda_common::CUDA_COMMON_PTX_HELPERS;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const MULTIMODAL_CUDA_BODY: &str = include_str!("shaders/multimodal.cu");

fn compile_mm_fn(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static FULL_SRC: OnceLock<String> = OnceLock::new();
    let src = FULL_SRC.get_or_init(|| format!("{CUDA_COMMON_PTX_HELPERS}\n{MULTIMODAL_CUDA_BODY}"));
    ctx.get_or_compile_source(entry, entry, KernelSpec::FMT_CUDA_NVRTC_SRC, src.as_bytes())
}

#[inline]
fn mm_dtype_code(dt: ScalarDType) -> ComputeResult<u64> {
    match dt {
        ScalarDType::F32 => Ok(0),
        ScalarDType::BF16 => Ok(1),
        ScalarDType::F16 => Ok(2),
        _ => Err(ComputeError::InvalidArgument("multimodal CUDA kernel supports F32, BF16, F16")),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_adaln_zero(
    ctx: &ComputeContext,
    x: &DenseTensor,
    shift: &DenseTensor,
    scale: &DenseTensor,
    gate: Option<&DenseTensor>,
    residual: Option<&DenseTensor>,
    eps: f32,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let d = xd[x.rank() - 1];
    let n = x.numel() / d;
    let dt_code = mm_dtype_code(x.dtype())?;
    let bcast_cond = u64::from(shift.numel() == d);
    let has_gr = u64::from(gate.is_some() && residual.is_some());
    let out_dims: Vec<i64> = (0..x.rank()).map(|i| xd[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    let kern = compile_mm_fn(ctx, "synop_adaln_zero")?;
    let bufs: [&dyn DeviceBuffer; 6] = [
        x.buffer(),
        shift.buffer(),
        scale.buffer(),
        gate.map_or(x.buffer(), |t| t.buffer()),
        residual.map_or(x.buffer(), |t| t.buffer()),
        out.buffer(),
    ];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n as u32, 256),
            &bufs,
            &[n as u64, d as u64, eps.to_bits() as u64, has_gr, bcast_cond, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_mrope_3d(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pos_t: &DenseTensor,
    pos_h: &DenseTensor,
    pos_w: &DenseTensor,
    theta_base: f32,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    if x.rank() != 4 {
        return Err(ComputeError::InvalidArgument("mrope_3d expects 4D x [B, H, S, D]"));
    }
    let (b, h, s, d) = (xd[0], xd[1], xd[2], xd[3]);
    let half_d = d / 2;
    let pairs_t = half_d / 3;
    let pairs_h = half_d / 3;
    let dt_code = mm_dtype_code(x.dtype())?;
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, s as i64, d as i64], x.dtype())?;
    let kern = compile_mm_fn(ctx, "synop_mrope_3d")?;
    let total = (b * h * s * half_d) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(total.div_ceil(256) as u32, 256),
            &[x.buffer(), pos_t.buffer(), pos_h.buffer(), pos_w.buffer(), out.buffer()],
            &[b as u64, h as u64, s as u64, d as u64, pairs_t as u64, pairs_h as u64, theta_base.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

pub fn cuda_natten_2d(
    ctx: &ComputeContext,
    q: &DenseTensor,
    k: &DenseTensor,
    v: &DenseTensor,
    kernel_size: usize,
    scale: f32,
) -> ComputeResult<DenseTensor> {
    let qd = q.dims();
    if q.rank() != 5 {
        return Err(ComputeError::InvalidArgument("natten_2d expects 5D [B, H, Ht, Wt, D]"));
    }
    let (b, h, ht, wt, d) = (qd[0], qd[1], qd[2], qd[3], qd[4]);
    if d > 128 {
        return Err(ComputeError::InvalidArgument("natten_2d CUDA kernel supports D <= 128"));
    }
    let dt_code = mm_dtype_code(q.dtype())?;
    let out = DenseTensor::allocate(ctx, &[b as i64, h as i64, ht as i64, wt as i64, d as i64], q.dtype())?;
    let kern = compile_mm_fn(ctx, "synop_natten_2d_fwd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [(b * h) as u32, (ht * wt).div_ceil(4) as u32, 1];
    grid.block = [32, 4, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &[q.buffer(), k.buffer(), v.buffer(), out.buffer()],
            &[(b * h) as u64, ht as u64, wt as u64, d as u64, kernel_size as u64, scale.to_bits() as u64, dt_code],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}

/// GPU STFT + Log-Mel Spectrogram via `cuFFT` + `cuBLASLt`:
/// `wav [B, L]`, `mel_fb [n_mels, n_fft/2 + 1]` -> `log_mel [B, n_frames, n_mels]`.
pub fn cuda_stft_log_mel(
    ctx: &ComputeContext,
    wav: &DenseTensor,
    mel_fb: &DenseTensor,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> ComputeResult<DenseTensor> {
    let wd = wav.dims();
    let md = mel_fb.dims();
    if wav.rank() != 2 || mel_fb.rank() != 2 {
        return Err(ComputeError::InvalidArgument("stft_log_mel expects wav [B, L] and mel_fb [n_mels, n_fft/2+1]"));
    }
    let (b, l) = (wd[0], wd[1]);
    let n_mels = md[0];
    let n_frames = if l >= win_length { (l - win_length) / hop_length + 1 } else { 1 };
    let f_bins = n_fft / 2 + 1;
    let rows = b * n_frames;

    // 1. Hann-windowed framing
    let frames = DenseTensor::allocate(ctx, &[rows as i64, n_fft as i64], ScalarDType::F32)?;
    let kern_f = compile_mm_fn(ctx, "synop_stft_frame_hann")?;
    let tot_f = (rows * n_fft) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_f.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot_f.div_ceil(256) as u32, 256),
            &[wav.buffer(), frames.buffer()],
            &[b as u64, l as u64, n_frames as u64, n_fft as u64, hop_length as u64, win_length as u64],
        ),
        &ctx.exec_ctx(),
    )?;

    // 2. cuFFT rfft_1d
    let spec = DenseTensor::allocate(ctx, &[rows as i64, f_bins as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_1d(ctx, &frames, &spec, rows, n_fft)?;

    // 3. Power spectrum
    let power = DenseTensor::allocate(ctx, &[rows as i64, f_bins as i64], ScalarDType::F32)?;
    let kern_p = compile_mm_fn(ctx, "synop_fft_power_spec")?;
    let tot_b = (rows * f_bins) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_p.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot_b.div_ceil(256) as u32, 256),
            &[spec.buffer(), power.buffer()],
            &[tot_b],
        ),
        &ctx.exec_ctx(),
    )?;

    // 4. Mel filterbank GEMM: [rows, f_bins] @ [n_mels, f_bins]^T -> [rows, n_mels]
    let mel = crate::ops::matmul_ex(ctx, &power, mel_fb, false, true)?;

    // 5. In-place log(max(x, 1e-6))
    let kern_l = compile_mm_fn(ctx, "synop_log_mel_inplace")?;
    let tot_m = (rows * n_mels) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern_l.as_ref(),
        &KernelArgs::new(LaunchGrid::new_1d(tot_m.div_ceil(256) as u32, 256), &[mel.buffer()], &[tot_m]),
        &ctx.exec_ctx(),
    )?;
    mel.reshape(&[b as i64, n_frames as i64, n_mels as i64])
}

pub fn cuda_rvq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    codebooks: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    let cd = codebooks.dims();
    if x.rank() != 2 || codebooks.rank() != 3 {
        return Err(ComputeError::InvalidArgument("rvq_quantize expects x [N, D] and codebooks [L, C, D]"));
    }
    let (n, d) = (xd[0], xd[1]);
    let (l, c) = (cd[0], cd[1]);
    if d > 128 {
        return Err(ComputeError::InvalidArgument("rvq_quantize CUDA kernel supports D <= 128"));
    }
    let out_q = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
    let out_ids = DenseTensor::allocate(ctx, &[n as i64, l as i64], ScalarDType::I32)?;
    let kern = compile_mm_fn(ctx, "synop_rvq_quantize")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(n as u32, 32),
            &[x.buffer(), codebooks.buffer(), out_q.buffer(), out_ids.buffer()],
            &[n as u64, l as u64, c as u64, d as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok((out_q, out_ids))
}

pub fn cuda_fsq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    levels: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let xd = x.dims();
    if x.rank() != 2 || levels.rank() != 1 {
        return Err(ComputeError::InvalidArgument("fsq_quantize expects x [N, D] and levels [D]"));
    }
    let (n, d) = (xd[0], xd[1]);
    let out_q = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
    let out_idx = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::I32)?;
    let kern = compile_mm_fn(ctx, "synop_fsq_quantize")?;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d((n as u64).div_ceil(256) as u32, 256),
            &[x.buffer(), levels.buffer(), out_q.buffer(), out_idx.buffer()],
            &[n as u64, d as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok((out_q, out_idx))
}

pub fn cuda_knn_3d(
    ctx: &ComputeContext,
    query: &DenseTensor,
    support: &DenseTensor,
    k: usize,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    let qd = query.dims();
    let sd = support.dims();
    if query.rank() != 3 || support.rank() != 3 || k == 0 || k > 32 {
        return Err(ComputeError::InvalidArgument("knn_3d expects query [B,N,D], support [B,M,D], 1 <= K <= 32"));
    }
    let (b, n, d, m) = (qd[0], qd[1], qd[2], sd[1]);
    let out_idx = DenseTensor::allocate(ctx, &[b as i64, n as i64, k as i64], ScalarDType::I32)?;
    let out_dist = DenseTensor::allocate(ctx, &[b as i64, n as i64, k as i64], ScalarDType::F32)?;
    let kern = compile_mm_fn(ctx, "synop_knn_nd")?;
    let mut grid = LaunchGrid::new_1d(1, 1);
    grid.grid = [b as u32, n.div_ceil(64) as u32, 1];
    grid.block = [64, 1, 1];
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            grid,
            &[query.buffer(), support.buffer(), out_idx.buffer(), out_dist.buffer()],
            &[b as u64, n as u64, m as u64, d as u64, k as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok((out_idx, out_dist))
}

pub fn cuda_scatter_add(
    ctx: &ComputeContext,
    src: &DenseTensor,
    index: &DenseTensor,
    dim_size: usize,
) -> ComputeResult<DenseTensor> {
    let sd = src.dims();
    if src.rank() != 2 || index.rank() != 1 {
        return Err(ComputeError::InvalidArgument("scatter_add expects src [E, D] and index [E]"));
    }
    let (e, d) = (sd[0], sd[1]);
    let out = DenseTensor::zeros(ctx, &[dim_size as i64, d as i64], ScalarDType::F32)?;
    let kern = compile_mm_fn(ctx, "synop_scatter_add_f32")?;
    let tot = (e * d) as u64;
    ctx.device().launch(
        ctx.stream().as_ref(),
        kern.as_ref(),
        &KernelArgs::new(
            LaunchGrid::new_1d(tot.div_ceil(256) as u32, 256),
            &[src.buffer(), index.buffer(), out.buffer()],
            &[e as u64, d as u64, dim_size as u64],
        ),
        &ctx.exec_ctx(),
    )?;
    Ok(out)
}
