//! Backend-dispatched GPU-native & parallel CPU Tensor FFT operators (`fft`, `ifft`, `rfft`, `irfft`,
//! `fft2`, `ifft2`, `rfft2`, `irfft2`, plus exact Wirtinger backward).
//!
//! Complex tensors use interleaved `[..., N, 2]` `f32` layout (`re, im`) for zero-copy GPU `float2`
//! access and seamless PyTorch `view_as_real` interoperability.

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::domains::parallel_for_ctx;
use crate::kernels::fft_cuda;
use crate::{fft_1d as cpu_fft_1d_c64, C64};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

fn ensure_f32_contiguous(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let xc = x.contiguous(ctx)?;
    if xc.dtype() != ScalarDType::F32 {
        xc.cast(ctx, ScalarDType::F32)
    } else {
        Ok(xc)
    }
}

/// 1D Complex FFT / IFFT on last complex dimension: `[..., N, 2] -> [..., N, 2]`.
pub fn fft_1d_tensor(ctx: &ComputeContext, x: &DenseTensor, inverse: bool) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if x.rank() < 2 || x.dims()[x.rank() - 1] != 2 {
        return Err(ComputeError::InvalidArgument("fft_1d_tensor expects complex tensor [..., N, 2]"));
    }
    let xc = ensure_f32_contiguous(ctx, x)?;
    let rank = xc.rank();
    let dims = xc.dims();
    let n = dims[rank - 2];
    let batch: usize = dims[..rank - 2].iter().product::<usize>().max(1);
    let out_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            fft_cuda::cuda_fft_1d_c64(ctx, &xc, &out, batch, n, inverse)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let s_ptr = xc.buffer().raw_ptr() as usize;
            let d_ptr = out.buffer().raw_ptr() as usize;
            parallel_for_ctx(ctx, batch, 1, move |start, end| {
                let mut buf = vec![C64::new(0.0, 0.0); n];
                for b in start..end {
                    let base = b * n * 2;
                    for (i, slot) in buf.iter_mut().enumerate() {
                        unsafe {
                            let p = (s_ptr as *const f32).add(base + i * 2);
                            *slot = C64::new(*p as f64, *p.add(1) as f64);
                        }
                    }
                    let y = cpu_fft_1d_c64(&buf, inverse);
                    for (i, yi) in y.iter().enumerate().take(n) {
                        unsafe {
                            let p = (d_ptr as *mut f32).add(base + i * 2);
                            *p = yi.re as f32;
                            *p.add(1) = yi.im as f32;
                        }
                    }
                }
            });
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = xc.to_device(ctx, &cpu)?;
            fft_1d_tensor(&cpu, &xh, inverse)?.to_device(&cpu, ctx)
        }
    }
}

/// 1D Real-to-Complex FFT: `[..., N] -> [..., N/2 + 1, 2]`.
pub fn rfft_1d_tensor(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if x.rank() < 1 {
        return Err(ComputeError::InvalidArgument("rfft_1d_tensor expects rank >= 1"));
    }
    let xc = ensure_f32_contiguous(ctx, x)?;
    let rank = xc.rank();
    let dims = xc.dims();
    let n = dims[rank - 1];
    let out_n = n / 2 + 1;
    let batch: usize = dims[..rank - 1].iter().product::<usize>().max(1);
    let mut out_dims: Vec<i64> = (0..rank - 1).map(|i| dims[i] as i64).collect();
    out_dims.push(out_n as i64);
    out_dims.push(2);
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            fft_cuda::cuda_rfft_1d(ctx, &xc, &out, batch, n)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let s_ptr = xc.buffer().raw_ptr() as usize;
            let d_ptr = out.buffer().raw_ptr() as usize;
            parallel_for_ctx(ctx, batch, 1, move |start, end| {
                let mut buf = vec![C64::new(0.0, 0.0); n];
                for b in start..end {
                    let s_base = b * n;
                    let d_base = b * out_n * 2;
                    for (i, slot) in buf.iter_mut().enumerate() {
                        unsafe { *slot = C64::new(*(s_ptr as *const f32).add(s_base + i) as f64, 0.0); }
                    }
                    let y = cpu_fft_1d_c64(&buf, false);
                    for (i, yi) in y.iter().enumerate().take(out_n) {
                        unsafe {
                            let p = (d_ptr as *mut f32).add(d_base + i * 2);
                            *p = yi.re as f32;
                            *p.add(1) = yi.im as f32;
                        }
                    }
                }
            });
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = xc.to_device(ctx, &cpu)?;
            rfft_1d_tensor(&cpu, &xh)?.to_device(&cpu, ctx)
        }
    }
}

/// 1D Complex-to-Real Inverse FFT: `[..., N/2 + 1, 2] -> [..., N]`.
pub fn irfft_1d_tensor(ctx: &ComputeContext, x: &DenseTensor, n: Option<usize>) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if x.rank() < 2 || x.dims()[x.rank() - 1] != 2 {
        return Err(ComputeError::InvalidArgument("irfft_1d_tensor expects complex tensor [..., M, 2]"));
    }
    let xc = ensure_f32_contiguous(ctx, x)?;
    let rank = xc.rank();
    let dims = xc.dims();
    let in_n = dims[rank - 2];
    let full_n = n.unwrap_or_else(|| (in_n.saturating_sub(1)) * 2);
    if full_n == 0 || full_n / 2 + 1 != in_n {
        return Err(ComputeError::InvalidArgument("irfft_1d_tensor: n mismatch with input frequency bins"));
    }
    let batch: usize = dims[..rank - 2].iter().product::<usize>().max(1);
    let mut out_dims: Vec<i64> = (0..rank - 2).map(|i| dims[i] as i64).collect();
    out_dims.push(full_n as i64);
    let out = DenseTensor::allocate(ctx, &out_dims, ScalarDType::F32)?;
    if out.numel() == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            fft_cuda::cuda_irfft_1d(ctx, &xc, &out, batch, full_n)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let s_ptr = xc.buffer().raw_ptr() as usize;
            let d_ptr = out.buffer().raw_ptr() as usize;
            parallel_for_ctx(ctx, batch, 1, move |start, end| {
                let mut buf = vec![C64::new(0.0, 0.0); full_n];
                for b in start..end {
                    let s_base = b * in_n * 2;
                    let d_base = b * full_n;
                    for (i, slot) in buf[..in_n].iter_mut().enumerate() {
                        unsafe {
                            let p = (s_ptr as *const f32).add(s_base + i * 2);
                            *slot = C64::new(*p as f64, *p.add(1) as f64);
                        }
                    }
                    for i in in_n..full_n {
                        let c = buf[full_n - i];
                        buf[i] = C64::new(c.re, -c.im);
                    }
                    let y = cpu_fft_1d_c64(&buf, true);
                    for (i, yi) in y.iter().enumerate().take(full_n) {
                        unsafe { *(d_ptr as *mut f32).add(d_base + i) = yi.re as f32; }
                    }
                }
            });
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = xc.to_device(ctx, &cpu)?;
            irfft_1d_tensor(&cpu, &xh, Some(full_n))?.to_device(&cpu, ctx)
        }
    }
}

fn transpose_c64_hw(ctx: &ComputeContext, x: &DenseTensor, batch: usize, h: usize, w: usize) -> ComputeResult<DenseTensor> {
    let out = DenseTensor::allocate(ctx, &[batch as i64, w as i64, h as i64, 2], ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            fft_cuda::cuda_transpose_c64_hw(ctx, x, &out, batch, h, w)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let s_ptr = x.buffer().raw_ptr();
            let d_ptr = out.buffer().raw_ptr();
            let hw = h * w;
            parallel_for_ctx(ctx, batch * hw, 256, move |start, end| {
                for idx in start..end {
                    let b = idx / hw;
                    let rem = idx - b * hw;
                    let r = rem / w;
                    let c = rem - r * w;
                    let src_i = (b * hw + r * w + c) * 2;
                    let dst_i = (b * hw + c * h + r) * 2;
                    unsafe {
                        *(d_ptr as *mut f32).add(dst_i) = *(s_ptr as *const f32).add(src_i);
                        *(d_ptr as *mut f32).add(dst_i + 1) = *(s_ptr as *const f32).add(src_i + 1);
                    }
                }
            });
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            transpose_c64_hw(&cpu, &xh, batch, h, w)?.to_device(&cpu, ctx)
        }
    }
}

/// 2D Complex FFT / IFFT over `[..., H, W, 2] -> [..., H, W, 2]` (100% GPU-native separable).
pub fn fft_2d_tensor(ctx: &ComputeContext, x: &DenseTensor, inverse: bool) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if x.rank() < 3 || x.dims()[x.rank() - 1] != 2 {
        return Err(ComputeError::InvalidArgument("fft_2d_tensor expects complex tensor [..., H, W, 2]"));
    }
    let xc = ensure_f32_contiguous(ctx, x)?;
    let rank = xc.rank();
    let dims = xc.dims();
    let h = dims[rank - 3];
    let w = dims[rank - 2];
    let batch: usize = dims[..rank - 3].iter().product::<usize>().max(1);
    let out_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();

    let x_row = fft_1d_tensor(ctx, &xc, inverse)?;
    let x_t = transpose_c64_hw(ctx, &x_row, batch, h, w)?;
    let y_t = fft_1d_tensor(ctx, &x_t, inverse)?;
    let y = transpose_c64_hw(ctx, &y_t, batch, w, h)?;
    y.reshape(&out_dims)
}

/// 2D Real-to-Complex FFT over `[..., H, W] -> [..., H, W/2 + 1, 2]`.
pub fn rfft_2d_tensor(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if x.rank() < 2 {
        return Err(ComputeError::InvalidArgument("rfft_2d_tensor expects rank >= 2"));
    }
    let xc = ensure_f32_contiguous(ctx, x)?;
    let rank = xc.rank();
    let dims = xc.dims();
    let h = dims[rank - 2];
    let w = dims[rank - 1];
    let w_f = w / 2 + 1;
    let batch: usize = dims[..rank - 2].iter().product::<usize>().max(1);
    let mut out_dims: Vec<i64> = (0..rank - 2).map(|i| dims[i] as i64).collect();
    out_dims.push(h as i64);
    out_dims.push(w_f as i64);
    out_dims.push(2);

    let x_row = rfft_1d_tensor(ctx, &xc)?;
    let x_t = transpose_c64_hw(ctx, &x_row, batch, h, w_f)?;
    let y_t = fft_1d_tensor(ctx, &x_t, false)?;
    let y = transpose_c64_hw(ctx, &y_t, batch, w_f, h)?;
    y.reshape(&out_dims)
}

/// 2D Complex-to-Real Inverse FFT over `[..., H, W/2 + 1, 2] -> [..., H, W]`.
pub fn irfft_2d_tensor(ctx: &ComputeContext, x: &DenseTensor, w_full: Option<usize>) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, x);
    if x.rank() < 3 || x.dims()[x.rank() - 1] != 2 {
        return Err(ComputeError::InvalidArgument("irfft_2d_tensor expects complex tensor [..., H, Wf, 2]"));
    }
    let xc = ensure_f32_contiguous(ctx, x)?;
    let rank = xc.rank();
    let dims = xc.dims();
    let h = dims[rank - 3];
    let w_f = dims[rank - 2];
    let w = w_full.unwrap_or_else(|| (w_f.saturating_sub(1)) * 2);
    let batch: usize = dims[..rank - 3].iter().product::<usize>().max(1);
    let mut out_dims: Vec<i64> = (0..rank - 3).map(|i| dims[i] as i64).collect();
    out_dims.push(h as i64);
    out_dims.push(w as i64);

    let x_t = transpose_c64_hw(ctx, &xc, batch, h, w_f)?;
    let y_t = fft_1d_tensor(ctx, &x_t, true)?;
    let y_hw = transpose_c64_hw(ctx, &y_t, batch, w_f, h)?;
    let y_real = irfft_1d_tensor(ctx, &y_hw, Some(w))?;
    y_real.reshape(&out_dims)
}

/// Exact Wirtinger backward for `fft_1d_tensor` / `ifft_1d_tensor`.
pub fn fft_1d_bwd(ctx: &ComputeContext, dy: &DenseTensor, inverse: bool) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dy);
    let dyc = ensure_f32_contiguous(ctx, dy)?;
    let n = dyc.dims()[dyc.rank() - 2];
    // For forward fft (inverse=false): adjoint wrt real inner product Re<dy, F x> is F^H dy = N * ifft(dy)
    // For inverse ifft (inverse=true): adjoint is (1/N) * fft(dy)
    let raw = fft_1d_tensor(ctx, &dyc, !inverse)?;
    let scale = if inverse { 1.0f32 / (n as f32) } else { n as f32 };
    scale_tensor_f32(ctx, &raw, scale)
}

/// Exact Wirtinger backward for `rfft_1d_tensor` (`dy: [..., N/2 + 1, 2]` -> `dx: [..., N]`).
pub fn rfft_1d_bwd(ctx: &ComputeContext, dy: &DenseTensor, n: usize) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dy);
    let dyc = ensure_f32_contiguous(ctx, dy)?;
    let rank = dyc.rank();
    let dims = dyc.dims();
    let freq_n = dims[rank - 2];
    let batch: usize = dims[..rank - 2].iter().product::<usize>().max(1);
    // Weight interior bins by 0.5 and multiply by N before irfft -> exact PyTorch rfft backward!
    let weighted = rfft_bwd_weight(ctx, &dyc, batch, freq_n, n, 0.5, n as f32)?;
    irfft_1d_tensor(ctx, &weighted, Some(n))
}

/// Exact Wirtinger backward for `irfft_1d_tensor` (`dy: [..., N]` -> `dx: [..., N/2 + 1, 2]`).
pub fn irfft_1d_bwd(ctx: &ComputeContext, dy: &DenseTensor) -> ComputeResult<DenseTensor> {
    ensure_contiguous!(ctx, dy);
    let dyc = ensure_f32_contiguous(ctx, dy)?;
    let n = dyc.dims()[dyc.rank() - 1];
    let freq = rfft_1d_tensor(ctx, &dyc)?;
    let rank = freq.rank();
    let freq_n = freq.dims()[rank - 2];
    let batch: usize = freq.dims()[..rank - 2].iter().product::<usize>().max(1);
    rfft_bwd_weight(ctx, &freq, batch, freq_n, n, 2.0, 1.0f32 / (n as f32))
}

fn scale_tensor_f32(ctx: &ComputeContext, x: &DenseTensor, scale: f32) -> ComputeResult<DenseTensor> {
    let dims: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &dims, ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            fft_cuda::cuda_fft_scale(ctx, x, &out, scale)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let s_ptr = x.buffer().raw_ptr();
            let d_ptr = out.buffer().raw_ptr();
            parallel_for_ctx(ctx, x.numel(), 256, move |start, end| {
                for i in start..end {
                    unsafe { *(d_ptr as *mut f32).add(i) = *(s_ptr as *const f32).add(i) * scale; }
                }
            });
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            scale_tensor_f32(&cpu, &xh, scale)?.to_device(&cpu, ctx)
        }
    }
}

fn rfft_bwd_weight(
    ctx: &ComputeContext,
    x: &DenseTensor,
    batch: usize,
    freq_n: usize,
    full_n: usize,
    interior_scale: f32,
    global_scale: f32,
) -> ComputeResult<DenseTensor> {
    let dims: Vec<i64> = (0..x.rank()).map(|i| x.dims()[i] as i64).collect();
    let out = DenseTensor::allocate(ctx, &dims, ScalarDType::F32)?;
    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda => {
            fft_cuda::cuda_rfft_bwd_weight(ctx, x, &out, batch, freq_n, full_n, interior_scale, global_scale)?;
            Ok(out)
        }
        DomainDispatchMode::NativeCpu => {
            let s_ptr = x.buffer().raw_ptr();
            let d_ptr = out.buffer().raw_ptr();
            let total = batch * freq_n;
            parallel_for_ctx(ctx, total, 256, move |start, end| {
                for gid in start..end {
                    let k = gid % freq_n;
                    let is_int = k > 0 && ((full_n & 1) != 0 || k < freq_n - 1);
                    let s = global_scale * if is_int { interior_scale } else { 1.0 };
                    unsafe {
                        let sp = (s_ptr as *const f32).add(gid * 2);
                        let dp = (d_ptr as *mut f32).add(gid * 2);
                        *dp = *sp * s;
                        *dp.add(1) = *sp.add(1) * s;
                    }
                }
            });
            Ok(out)
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let xh = x.to_device(ctx, &cpu)?;
            rfft_bwd_weight(&cpu, &xh, batch, freq_n, full_n, interior_scale, global_scale)?.to_device(&cpu, ctx)
        }
    }
}
