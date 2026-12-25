//! Non-contiguous strided view materialization (`make_contiguous`) and
//! zero-copy strided binary elementwise dispatch (`strided_binary_op`).

use synop_dtype::ScalarDType;

use crate::backend::{resolve_dispatch_mode, shared_cpu_bridge_ctx, DomainDispatchMode};
use crate::domains::parallel_for_ctx;
use crate::kernels::strided_cuda;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Materializes a non-contiguous strided `DenseTensor` into a contiguous `DenseTensor`.
pub fn make_contiguous(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    if x.is_contiguous() {
        return Ok(x.clone());
    }
    let rank = x.rank();
    let dims = x.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();
    let numel = x.numel();
    let out = DenseTensor::allocate(ctx, &out_dims, x.dtype())?;
    if numel == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda if matches!(x.dtype(), ScalarDType::F32 | ScalarDType::BF16) => {
            strided_cuda::cuda_strided_copy_nd(ctx, x, &out)?;
            return Ok(out);
        }
        DomainDispatchMode::HostBridged | DomainDispatchMode::NativeCuda => {
            // Copy full underlying storage buffer to host, materialize strided view on CPU,
            // and upload contiguous bytes back to `ctx` (zero recursion with `to_device`).
            let raw_len = x.buffer().byte_len();
            let mut raw_src = vec![0u8; raw_len];
            if raw_len > 0 {
                ctx.device().copy_async(
                    ctx.stream().as_ref(),
                    synop_hal::CopyEndpoint::device_buf(x.buffer(), 0),
                    synop_hal::CopyEndpoint::host_slice_mut(&mut raw_src, false),
                    raw_len,
                )?;
                ctx.synchronize()?;
            }
            let bsz = x.dtype().byte_size();
            let strides = x.strides_slice();
            let mut d_arr = [1usize; 8];
            let mut s_arr = [0isize; 8];
            for i in 0..rank {
                d_arr[i] = dims[i];
                s_arr[i] = strides[i] as isize;
            }
            let off_i = x.storage_offset() as isize;
            let mut dst_bytes = vec![0u8; numel * bsz];
            for idx in 0..numel {
                let mut rem = idx;
                let mut src_off = off_i;
                for i in (0..rank).rev() {
                    let c = rem % d_arr[i];
                    rem /= d_arr[i];
                    src_off += (c as isize) * s_arr[i];
                }
                let src_byte = (src_off as usize) * bsz;
                dst_bytes[idx * bsz..(idx + 1) * bsz]
                    .copy_from_slice(&raw_src[src_byte..src_byte + bsz]);
            }
            return DenseTensor::from_raw_bytes(ctx, &out_dims, x.storage_format(), &dst_bytes);
        }
        DomainDispatchMode::NativeCpu => {}
    }

    let bsz = x.dtype().byte_size();
    let src_addr = x.buffer().raw_ptr() as usize;
    let dst_addr = out.buffer().raw_ptr() as usize;
    let strides = x.strides_slice();
    let mut d_arr = [1usize; 8];
    let mut s_arr = [0isize; 8];
    for i in 0..rank {
        d_arr[i] = dims[i];
        s_arr[i] = strides[i] as isize;
    }
    let off_i = x.storage_offset() as isize;
    parallel_for_ctx(ctx, numel, 256, move |start, end| {
        for idx in start..end {
            let mut rem = idx;
            let mut src_off = off_i;
            for i in (0..rank).rev() {
                let c = rem % d_arr[i];
                rem /= d_arr[i];
                src_off += (c as isize) * s_arr[i];
            }
            unsafe {
                std::ptr::copy_nonoverlapping(
                    (src_addr as *const u8).add((src_off as usize) * bsz),
                    (dst_addr as *mut u8).add(idx * bsz),
                    bsz,
                );
            }
        }
    });
    Ok(out)
}

/// Zero-copy strided binary elementwise op (`op_code`: `0=add, 1=sub, 2=mul, 3=div`).
pub fn strided_binary_op(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    op_code: u64,
) -> ComputeResult<DenseTensor> {
    if a.rank() != b.rank() || a.dims()[..a.rank()] != b.dims()[..b.rank()] {
        return Err(ComputeError::InvalidArgument(
            "strided_binary_op requires matching tensor shapes",
        ));
    }
    if a.dtype() != b.dtype() {
        return Err(ComputeError::InvalidArgument(
            "strided_binary_op requires matching dtypes",
        ));
    }
    let rank = a.rank();
    let dims = a.dims();
    let out_dims: Vec<i64> = (0..rank).map(|i| dims[i] as i64).collect();
    let numel = a.numel();
    let out = DenseTensor::allocate(ctx, &out_dims, a.dtype())?;
    if numel == 0 {
        return Ok(out);
    }

    match resolve_dispatch_mode(ctx)? {
        DomainDispatchMode::NativeCuda
            if rank <= 4 && matches!(a.dtype(), ScalarDType::F32 | ScalarDType::BF16) =>
        {
            strided_cuda::cuda_strided_binary_op(ctx, a, b, &out, op_code)?;
            return Ok(out);
        }
        DomainDispatchMode::NativeCpu if a.dtype() == ScalarDType::F32 => {
            let a_ptr = a.buffer().raw_ptr() as usize;
            let b_ptr = b.buffer().raw_ptr() as usize;
            let o_ptr = out.buffer().raw_ptr() as usize;
            let mut d_arr = [1usize; 8];
            let mut sa = [0isize; 8];
            let mut sb = [0isize; 8];
            let a_st = a.strides_slice();
            let b_st = b.strides_slice();
            for i in 0..rank {
                d_arr[i] = dims[i];
                sa[i] = a_st[i] as isize;
                sb[i] = b_st[i] as isize;
            }
            let oa = a.storage_offset() as isize;
            let ob = b.storage_offset() as isize;
            parallel_for_ctx(ctx, numel, 256, move |start, end| {
                for idx in start..end {
                    let mut rem = idx;
                    let mut ia = oa;
                    let mut ib = ob;
                    for i in (0..rank).rev() {
                        let c = rem % d_arr[i];
                        rem /= d_arr[i];
                        ia += (c as isize) * sa[i];
                        ib += (c as isize) * sb[i];
                    }
                    unsafe {
                        let va = *(a_ptr as *const f32).add(ia as usize);
                        let vb = *(b_ptr as *const f32).add(ib as usize);
                        let res = match op_code {
                            0 => va + vb,
                            1 => va - vb,
                            2 => va * vb,
                            _ => va / vb,
                        };
                        *(o_ptr as *mut f32).add(idx) = res;
                    }
                }
            });
            return Ok(out);
        }
        DomainDispatchMode::HostBridged => {
            let cpu = shared_cpu_bridge_ctx()?;
            let ah = a.to_device(ctx, &cpu)?;
            let bh = b.to_device(ctx, &cpu)?;
            return strided_binary_op(&cpu, &ah, &bh, op_code)?.to_device(&cpu, ctx);
        }
        _ => {}
    }

    let ac = a.contiguous(ctx)?;
    let bc = b.contiguous(ctx)?;
    match op_code {
        0 => crate::ops::add(ctx, &ac, &bc),
        1 => crate::universal_ops::sub(ctx, &ac, &bc),
        2 => crate::universal_ops::mul(ctx, &ac, &bc),
        _ => crate::tensor_core_ops::binary_broadcast(ctx, &ac, &bc, crate::BinaryBroadcastOp::Div),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tensor::ComputeContext;

    #[test]
    fn slice_view_zero_offset_shrink_updates_byte_len_and_io_exact() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let data: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let base = DenseTensor::from_f32_slice(&ctx, &[4, 6], &data).unwrap();
        // Zero-offset shrunk contiguous slice: shape [2, 6], numel=12 -> byte_len MUST be 48, not 96!
        let v = base.slice_view(0, 0, 2, 1).unwrap();
        assert!(v.is_contiguous());
        assert_eq!(v.numel(), 12);
        assert_eq!(v.byte_len(), 48);
        assert_eq!(v.as_host_bytes().unwrap().len(), 48);
        assert_eq!(v.to_raw_bytes(&ctx).unwrap().len(), 48);
        let roundtrip = v.to_device(&ctx, &ctx).unwrap();
        assert_eq!(roundtrip.to_f32_vec(&ctx).unwrap(), data[..12].to_vec());
    }

    #[test]
    fn expand_view_updates_byte_len_and_materializes_accurately() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let base = DenseTensor::from_f32_slice(&ctx, &[1, 4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let exp = base.expand_view(&[3, 4]).unwrap();
        assert!(!exp.is_contiguous());
        assert_eq!(exp.numel(), 12);
        assert_eq!(exp.byte_len(), 48);
        assert!(exp.as_host_f32().is_err(), "non-contiguous view must reject raw as_host_f32");
        assert_eq!(
            exp.to_f32_vec(&ctx).unwrap(),
            vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        );
        exp.assert_finite("expand_clean").unwrap();
    }

    #[test]
    fn mutable_optimizer_rejects_non_contiguous_param_instead_of_corrupting_offset0() {
        let ctx = ComputeContext::cpu(2).expect("cpu ctx");
        let base = DenseTensor::from_f32_slice(&ctx, &[4, 4], &[1.0; 16]).unwrap();
        let mut non_contig_param = base.transpose_view(0, 1).unwrap();
        let grad = DenseTensor::from_f32_slice(&ctx, &[4, 4], &[0.1; 16]).unwrap();
        let mut m = DenseTensor::zeros(&ctx, &[4, 4], ScalarDType::F32).unwrap();
        let mut v = DenseTensor::zeros(&ctx, &[4, 4], ScalarDType::F32).unwrap();
        assert!(
            crate::ops::adamw_step(&ctx, &mut non_contig_param, &grad, &mut m, &mut v, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1)
                .is_err()
        );
        // Contiguous param with non-contiguous grad MUST succeed cleanly!
        let mut contig_param = DenseTensor::from_f32_slice(&ctx, &[4, 4], &[1.0; 16]).unwrap();
        let non_contig_grad = grad.transpose_view(0, 1).unwrap();
        crate::ops::adamw_step(&ctx, &mut contig_param, &non_contig_grad, &mut m, &mut v, 1e-3, 0.9, 0.999, 1e-8, 0.01, 1)
            .expect("contiguous param + strided grad must succeed");
    }
}
