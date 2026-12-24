//! CUDA launchers for Audio / Speech / Tokenizer architectures:
//! `stft_log_mel` (cuFFT + cuBLASLt), `rvq_quantize`, `fsq_quantize`, `conformer_conv_module`, `ctc_loss_gpu`.

use std::sync::{Arc, OnceLock};

use synop_dtype::ScalarDType;
use synop_hal::{CompiledKernel, LaunchGrid};

use crate::kernels::cuda_common::{compile_cuda_with_common, float_dtype_code, launch_1d, launch_grid};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

const AUDIO_ARCH_CUDA_BODY: &str = include_str!("shaders/audio_arch.cu");

fn compile_audio(ctx: &ComputeContext, entry: &'static str) -> ComputeResult<Arc<dyn CompiledKernel>> {
    static SRC: OnceLock<String> = OnceLock::new();
    compile_cuda_with_common(ctx, &SRC, AUDIO_ARCH_CUDA_BODY, entry)
}

pub fn cuda_stft_log_mel(
    ctx: &ComputeContext,
    wav: &DenseTensor,
    mel_fb: &DenseTensor,
    n_fft: usize,
    hop_length: usize,
    win_length: usize,
) -> ComputeResult<DenseTensor> {
    if wav.rank() != 2 || mel_fb.rank() != 2 {
        return Err(ComputeError::InvalidArgument("stft_log_mel expects wav [B, L] and mel_fb [n_mels, n_fft/2+1]"));
    }
    let (b, l) = (wav.dims()[0], wav.dims()[1]);
    let n_mels = mel_fb.dims()[0];
    let n_frames = if l >= win_length { (l - win_length) / hop_length + 1 } else { 1 };
    let f_bins = n_fft / 2 + 1;
    let rows = b * n_frames;

    let frames = DenseTensor::allocate(ctx, &[rows as i64, n_fft as i64], ScalarDType::F32)?;
    let kern_f = compile_audio(ctx, "synop_stft_frame_hann")?;
    launch_1d(
        ctx,
        &kern_f,
        (rows * n_fft) as u64,
        256,
        &[wav.buffer(), frames.buffer()],
        &[b as u64, l as u64, n_frames as u64, n_fft as u64, hop_length as u64, win_length as u64],
    )?;

    let spec = DenseTensor::allocate(ctx, &[rows as i64, f_bins as i64, 2], ScalarDType::F32)?;
    crate::kernels::fft_cuda::cuda_rfft_1d(ctx, &frames, &spec, rows, n_fft)?;

    let power = DenseTensor::allocate(ctx, &[rows as i64, f_bins as i64], ScalarDType::F32)?;
    let kern_p = compile_audio(ctx, "synop_fft_power_spec")?;
    let tot_b = (rows * f_bins) as u64;
    launch_1d(ctx, &kern_p, tot_b, 256, &[spec.buffer(), power.buffer()], &[tot_b])?;

    let mel = crate::ops::matmul_ex(ctx, &power, mel_fb, false, true)?;
    let kern_l = compile_audio(ctx, "synop_log_mel_inplace")?;
    let tot_m = (rows * n_mels) as u64;
    launch_1d(ctx, &kern_l, tot_m, 256, &[mel.buffer()], &[tot_m])?;
    mel.reshape(&[b as i64, n_frames as i64, n_mels as i64])
}

pub fn cuda_rvq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    codebooks: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    if x.rank() != 2 || codebooks.rank() != 3 {
        return Err(ComputeError::InvalidArgument("rvq_quantize expects x [N, D] and codebooks [L, C, D]"));
    }
    let (n, d) = (x.dims()[0], x.dims()[1]);
    let (l, c) = (codebooks.dims()[0], codebooks.dims()[1]);
    if d > 128 {
        return Err(ComputeError::InvalidArgument("rvq_quantize CUDA kernel supports D <= 128"));
    }
    let out_q = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
    let out_ids = DenseTensor::allocate(ctx, &[n as i64, l as i64], ScalarDType::I32)?;
    let kern = compile_audio(ctx, "synop_rvq_quantize")?;
    launch_grid(
        ctx,
        &kern,
        LaunchGrid::new_1d(n as u32, 32),
        &[x.buffer(), codebooks.buffer(), out_q.buffer(), out_ids.buffer()],
        &[n as u64, l as u64, c as u64, d as u64],
    )?;
    Ok((out_q, out_ids))
}

pub fn cuda_fsq_quantize(
    ctx: &ComputeContext,
    x: &DenseTensor,
    levels: &DenseTensor,
) -> ComputeResult<(DenseTensor, DenseTensor)> {
    if x.rank() != 2 || levels.rank() != 1 {
        return Err(ComputeError::InvalidArgument("fsq_quantize expects x [N, D] and levels [D]"));
    }
    let (n, d) = (x.dims()[0], x.dims()[1]);
    let out_q = DenseTensor::allocate(ctx, &[n as i64, d as i64], ScalarDType::F32)?;
    let out_idx = DenseTensor::allocate(ctx, &[n as i64], ScalarDType::I32)?;
    let kern = compile_audio(ctx, "synop_fsq_quantize")?;
    launch_1d(
        ctx,
        &kern,
        n as u64,
        256,
        &[x.buffer(), levels.buffer(), out_q.buffer(), out_idx.buffer()],
        &[n as u64, d as u64],
    )?;
    Ok((out_q, out_idx))
}

pub fn cuda_conformer_conv_module(
    ctx: &ComputeContext,
    x: &DenseTensor,
    pw1_w: &DenseTensor,
    dw_w: &DenseTensor,
    pw2_w: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    let xd = x.dims();
    let (b, t, d) = (xd[0], xd[1], xd[2]);
    let k = dw_w.dims()[1];
    let dt_code = float_dtype_code(x.dtype())?;
    let x_2d = x.reshape(&[(b * t) as i64, d as i64])?;
    let h1 = crate::ops::matmul_ex(ctx, &x_2d, pw1_w, false, true)?;
    let h_dw = DenseTensor::allocate(ctx, &[b as i64, t as i64, d as i64], x.dtype())?;
    let kern = compile_audio(ctx, "synop_conformer_glu_dwconv_silu")?;
    launch_1d(
        ctx,
        &kern,
        (b * t * d) as u64,
        256,
        &[h1.buffer(), dw_w.buffer(), h_dw.buffer()],
        &[b as u64, t as u64, d as u64, k as u64, dt_code],
    )?;
    let h_dw2 = h_dw.reshape(&[(b * t) as i64, d as i64])?;
    let y = crate::ops::matmul_ex(ctx, &h_dw2, pw2_w, false, true)?;
    y.reshape(&[b as i64, t as i64, d as i64])
}

pub fn cuda_ctc_loss_gpu(
    ctx: &ComputeContext,
    log_probs: &DenseTensor,
    targets: &DenseTensor,
    input_lengths: &DenseTensor,
    target_lengths: &DenseTensor,
    blank: usize,
) -> ComputeResult<DenseTensor> {
    let ld = log_probs.dims();
    let td = targets.dims();
    let (t_max, b, v, l_max) = (ld[0], ld[1], ld[2], td[1]);
    let out = DenseTensor::allocate(ctx, &[b as i64], ScalarDType::F32)?;
    let kern = compile_audio(ctx, "synop_ctc_loss_fwd")?;
    launch_grid(
        ctx,
        &kern,
        LaunchGrid::new_1d(b as u32, 256),
        &[log_probs.buffer(), targets.buffer(), input_lengths.buffer(), target_lengths.buffer(), out.buffer()],
        &[t_max as u64, b as u64, v as u64, l_max as u64, blank as u64],
    )?;
    Ok(out)
}
