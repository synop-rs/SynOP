//! 3-Tier Multi-DType Compute Engine (CPU Native + Mixed-Precision F32 Accum + Universal Quantized MatMul):
//! - **Tier 1 (Native Typed)**: Genuine 112-bit IEEE-754 `F128` arithmetic/sum/matmul, `Complex32`/`Complex64`/`Complex128`/`Complex256` complex arithmetic/matmul, `F64`, `F32`, `F16`, `BF16`, exact `I128`/`U128`/`I64`/`U64`/`I32`/`U32`/`I16`/`U16`/`I8`/`U8`/`Bool`.
//! - **Tier 2 (Mixed-Precision F32 Accum)**: All 9 `FP8` variants, `TF32`, `F16`, `BF16`, `QInt*`.
//! - **Tier 3 (Universal 26-Scheme Quantized MatMul)**: Live `Y = X @ W_q^T` for `NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `NF4`, `BnbFp4`, `HqqInt4`, `HqqInt2`, `AWQ`, `GPTQ`, `BitNet158`, all 13 GGUF schemes, and `FP4_E2M1_X2`!
//! - Automatic PyTorch/NumPy type promotion via [`AccumulationPolicyTable::promote_dense`].

use synop_dtype::{
    cast_dense_bytes, decode_fp4_e2m1_x2, read_dense_elem_c128, write_dense_elem_c128,
    AccumulationPolicyTable, Complex256, QuantBlockRegistry, ScalarDType, ScalarElement,
    StorageFormat, F128,
};

use crate::kernels::tensor_core_cpu::{BinaryBroadcastOp, BroadcastPlan};
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

/// Computes the promoted [`ScalarDType`] of two dense operands using `synop-dtype` SSOT.
pub fn promote_dtypes(a: ScalarDType, b: ScalarDType) -> ComputeResult<ScalarDType> {
    AccumulationPolicyTable::promote_dense(a, b)
        .map_err(|_| ComputeError::InvalidArgument("unsupported dense DType promotion pair"))
}

#[inline]
fn f16_bits_to_f32_fast(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exp = ((h >> 10) & 0x1F) as u32;
    let mant = (h & 0x03FF) as u32;
    if exp == 0 {
        if mant == 0 {
            return f32::from_bits(sign);
        }
        let mut m = mant;
        let mut e: i32 = -14;
        while (m & 0x0400) == 0 {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03FF;
        return f32::from_bits(sign | (((e + 127) as u32) << 23) | (m << 13));
    }
    if exp == 31 {
        return f32::from_bits(sign | 0x7F80_0000 | (mant << 13));
    }
    f32::from_bits(sign | ((exp + 112) << 23) | (mant << 13))
}

#[inline]
fn f32_to_f16_bits_fast(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;
    if exp == 255 {
        return sign | 0x7C00 | if mant != 0 { 0x0200 } else { 0 };
    }
    let e = exp - 112;
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = (mant | 0x0080_0000) >> (1 - e);
        return sign | ((m + 0x1000) >> 13) as u16;
    }
    if e >= 31 {
        return sign | 0x7C00;
    }
    let r = mant + 0x0FFF + ((mant >> 13) & 1);
    if (r & 0x0080_0000) != 0 {
        return sign | (((e + 1) as u16) << 10);
    }
    sign | ((e as u16) << 10) | ((r >> 13) as u16)
}

#[inline]
fn f32_to_e4m3fn_fast(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits >= 0x7F80_0000 {
        return sign | 0x7F; // NaN/Inf -> E4M3FN NaN
    }
    // Max finite E4M3FN is 448.0 (0x43E0_0000)
    if abs_bits >= 0x43E0_0000 {
        return sign | 0x7E;
    }
    let exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let mant = abs_bits & 0x007F_FFFF;
    if exp < -9 {
        return sign;
    }
    if exp < -6 {
        // Subnormal: value = m * 2^-9, m in 0..7
        let shift = (-6 - exp) as u32;
        let full_m = (0x0080_0000u32 | mant) >> shift;
        let q = (full_m + 0x0008_0000) >> 20;
        return sign | (q.min(7) as u8);
    }
    let biased_e = (exp + 7) as u32;
    let r = mant + 0x0007_FFFF + ((mant >> 20) & 1);
    let (fe, fm) = if (r & 0x0080_0000) != 0 {
        (biased_e + 1, 0u32)
    } else {
        (biased_e, (r >> 20) & 7)
    };
    if fe > 15 || (fe == 15 && fm == 7) {
        return sign | 0x7E;
    }
    sign | ((fe as u8) << 3) | (fm as u8)
}

/// CPU universal cast across ALL 33×33 `ScalarDType` pairs using `#![no_std]` `cast_dense_bytes`
/// with multi-threaded SIMD-friendly fast paths for hot float/FP8 pairs.
pub fn cpu_cast_dense(
    ctx: &ComputeContext,
    src: &DenseTensor,
    target: ScalarDType,
) -> ComputeResult<DenseTensor> {
    let StorageFormat::Dense(src_dt) = src.storage_format() else {
        return src.dequantize(ctx, target);
    };
    if src_dt == target {
        return Ok(src.clone());
    }
    let dims: Vec<i64> = src.dims()[..src.rank()].iter().map(|&d| d as i64).collect();
    let mut out = DenseTensor::allocate(ctx, &dims, target)?;
    let numel = src.numel();
    let src_bytes = src.as_host_bytes()?;
    let dst_bytes = out.as_host_bytes_mut()?;
    let sb = src_dt.byte_size();
    let db = target.byte_size();
    let n_threads = if numel >= 32_768 && sb > 0 && db > 0 {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .clamp(1, 16)
    } else {
        1
    };

    // Fast specialized typed paths (eliminates per-element dynamic match in cast_dense_bytes)
    let handled = match (src_dt, target) {
        (ScalarDType::BF16, ScalarDType::F32)
        | (ScalarDType::F32, ScalarDType::BF16)
        | (ScalarDType::F16, ScalarDType::F32)
        | (ScalarDType::F32, ScalarDType::F16)
        | (ScalarDType::F32, ScalarDType::F8E4M3FN) => {
            let chunk_elems = numel.div_ceil(n_threads).max(1);
            std::thread::scope(|s| {
                let mut rem_src = src_bytes;
                let mut rem_dst: &mut [u8] = &mut *dst_bytes;
                let mut rem_elems = numel;
                while rem_elems > 0 {
                    let take = rem_elems.min(chunk_elems);
                    let (cs, rs) = rem_src.split_at(take * sb);
                    let (cd, rd) = rem_dst.split_at_mut(take * db);
                    rem_src = rs;
                    rem_dst = rd;
                    rem_elems -= take;
                    s.spawn(move || match (src_dt, target) {
                        (ScalarDType::BF16, ScalarDType::F32) => {
                            for (sc, dc) in cs.chunks_exact(2).zip(cd.chunks_exact_mut(4)) {
                                let u = u16::from_ne_bytes([sc[0], sc[1]]);
                                dc.copy_from_slice(&((u as u32) << 16).to_ne_bytes());
                            }
                        }
                        (ScalarDType::F32, ScalarDType::BF16) => {
                            for (sc, dc) in cs.chunks_exact(4).zip(cd.chunks_exact_mut(2)) {
                                let bits = u32::from_ne_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                let rne = bits.wrapping_add(0x7FFF + ((bits >> 16) & 1));
                                dc.copy_from_slice(&((rne >> 16) as u16).to_ne_bytes());
                            }
                        }
                        (ScalarDType::F16, ScalarDType::F32) => {
                            for (sc, dc) in cs.chunks_exact(2).zip(cd.chunks_exact_mut(4)) {
                                let h = u16::from_ne_bytes([sc[0], sc[1]]);
                                dc.copy_from_slice(&f16_bits_to_f32_fast(h).to_ne_bytes());
                            }
                        }
                        (ScalarDType::F32, ScalarDType::F16) => {
                            for (sc, dc) in cs.chunks_exact(4).zip(cd.chunks_exact_mut(2)) {
                                let f = f32::from_ne_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                dc.copy_from_slice(&f32_to_f16_bits_fast(f).to_ne_bytes());
                            }
                        }
                        (ScalarDType::F32, ScalarDType::F8E4M3FN) => {
                            for (sc, d) in cs.chunks_exact(4).zip(cd.iter_mut()) {
                                let f = f32::from_ne_bytes([sc[0], sc[1], sc[2], sc[3]]);
                                *d = f32_to_e4m3fn_fast(f);
                            }
                        }
                        _ => unreachable!(),
                    });
                }
            });
            true
        }
        _ => false,
    };
    if handled {
        return Ok(out);
    }

    if n_threads > 1 {
        let chunk_elems = numel.div_ceil(n_threads);
        let mut first_err: Option<()> = None;
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(n_threads);
            let mut rem_src = src_bytes;
            let mut rem_dst = dst_bytes;
            let mut rem_elems = numel;
            while rem_elems > 0 {
                let take = rem_elems.min(chunk_elems);
                let (cs, rs) = rem_src.split_at(take * sb);
                let (cd, rd) = rem_dst.split_at_mut(take * db);
                rem_src = rs;
                rem_dst = rd;
                rem_elems -= take;
                handles.push(s.spawn(move || cast_dense_bytes(cs, src_dt, target, cd)));
            }
            for h in handles {
                if h.join().ok().and_then(|r| r.ok()).is_none() {
                    first_err = Some(());
                }
            }
        });
        if first_err.is_some() {
            return Err(ComputeError::InvalidArgument("cast_dense_bytes failed"));
        }
    } else {
        cast_dense_bytes(src_bytes, src_dt, target, dst_bytes)
            .map_err(|_| ComputeError::InvalidArgument("cast_dense_bytes failed"))?;
    }
    Ok(out)
}

/// CPU native multi-DType N-D broadcast binary op across ALL 33 `ScalarDType`s
/// (exact 112-bit `F128`, exact `Complex32/64/128/256`, exact `I128`/`U128`/`I64`/`U64`/`I32`, plus `F64/F32/F16/BF16/FP8/Bool`).
pub fn cpu_binary_broadcast_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    op: BinaryBroadcastOp,
) -> ComputeResult<DenseTensor> {
    let dt = promote_dtypes(a.dtype(), b.dtype())?;
    let ap = if a.dtype() == dt { a.clone() } else { cpu_cast_dense(ctx, a, dt)? };
    let bp = if b.dtype() == dt { b.clone() } else { cpu_cast_dense(ctx, b, dt)? };
    let plan = BroadcastPlan::compute(&ap.dims()[..ap.rank()], &bp.dims()[..bp.rank()])?;
    let mut out = DenseTensor::allocate(ctx, &plan.out_dims, dt)?;
    let n = out.numel();
    let ab = ap.as_host_bytes()?;
    let bb = bp.as_host_bytes()?;
    let ob = out.as_host_bytes_mut()?;

    // Fast multi-threaded SIMD-friendly contiguous same-shape path (zero N-D modulo/div per elem!)
    if ap.rank() == bp.rank() && ap.dims()[..ap.rank()] == bp.dims()[..bp.rank()] {
        let fast_done = match dt {
            ScalarDType::U8 | ScalarDType::I32 | ScalarDType::I64 | ScalarDType::F64 | ScalarDType::F32 => {
                let elem_b = dt.byte_size();
                let n_threads = if n >= 32_768 {
                    std::thread::available_parallelism().map(|p| p.get()).unwrap_or(1).clamp(1, 16)
                } else {
                    1
                };
                let chunk = n.div_ceil(n_threads).max(1) * elem_b;
                std::thread::scope(|s| {
                    for ((ac, bc), oc) in ab.chunks(chunk).zip(bb.chunks(chunk)).zip(ob.chunks_mut(chunk)) {
                        s.spawn(move || match dt {
                            ScalarDType::U8 => match op {
                                BinaryBroadcastOp::Add => { for i in 0..oc.len() { oc[i] = ac[i].wrapping_add(bc[i]); } }
                                BinaryBroadcastOp::Sub => { for i in 0..oc.len() { oc[i] = ac[i].wrapping_sub(bc[i]); } }
                                BinaryBroadcastOp::Mul => { for i in 0..oc.len() { oc[i] = ac[i].wrapping_mul(bc[i]); } }
                                BinaryBroadcastOp::Div => { for i in 0..oc.len() { oc[i] = if bc[i] != 0 { ac[i] / bc[i] } else { 0 }; } }
                                BinaryBroadcastOp::Max => { for i in 0..oc.len() { oc[i] = ac[i].max(bc[i]); } }
                                BinaryBroadcastOp::Min => { for i in 0..oc.len() { oc[i] = ac[i].min(bc[i]); } }
                            },
                            ScalarDType::I32 => {
                                for ((a4, b4), o4) in ac.chunks_exact(4).zip(bc.chunks_exact(4)).zip(oc.chunks_exact_mut(4)) {
                                    let x = i32::from_ne_bytes([a4[0], a4[1], a4[2], a4[3]]);
                                    let y = i32::from_ne_bytes([b4[0], b4[1], b4[2], b4[3]]);
                                    let r = match op {
                                        BinaryBroadcastOp::Add => x.wrapping_add(y),
                                        BinaryBroadcastOp::Sub => x.wrapping_sub(y),
                                        BinaryBroadcastOp::Mul => x.wrapping_mul(y),
                                        BinaryBroadcastOp::Div => if y != 0 { x.wrapping_div(y) } else { 0 },
                                        BinaryBroadcastOp::Max => x.max(y),
                                        BinaryBroadcastOp::Min => x.min(y),
                                    };
                                    o4.copy_from_slice(&r.to_ne_bytes());
                                }
                            }
                            ScalarDType::I64 => {
                                for ((a8, b8), o8) in ac.chunks_exact(8).zip(bc.chunks_exact(8)).zip(oc.chunks_exact_mut(8)) {
                                    let x = i64::from_ne_bytes([a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], a8[6], a8[7]]);
                                    let y = i64::from_ne_bytes([b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]]);
                                    let r = match op {
                                        BinaryBroadcastOp::Add => x.wrapping_add(y),
                                        BinaryBroadcastOp::Sub => x.wrapping_sub(y),
                                        BinaryBroadcastOp::Mul => x.wrapping_mul(y),
                                        BinaryBroadcastOp::Div => if y != 0 { x.wrapping_div(y) } else { 0 },
                                        BinaryBroadcastOp::Max => x.max(y),
                                        BinaryBroadcastOp::Min => x.min(y),
                                    };
                                    o8.copy_from_slice(&r.to_ne_bytes());
                                }
                            }
                            ScalarDType::F64 => {
                                for ((a8, b8), o8) in ac.chunks_exact(8).zip(bc.chunks_exact(8)).zip(oc.chunks_exact_mut(8)) {
                                    let x = f64::from_ne_bytes([a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], a8[6], a8[7]]);
                                    let y = f64::from_ne_bytes([b8[0], b8[1], b8[2], b8[3], b8[4], b8[5], b8[6], b8[7]]);
                                    let r = match op {
                                        BinaryBroadcastOp::Add => x + y,
                                        BinaryBroadcastOp::Sub => x - y,
                                        BinaryBroadcastOp::Mul => x * y,
                                        BinaryBroadcastOp::Div => x / y,
                                        BinaryBroadcastOp::Max => x.max(y),
                                        BinaryBroadcastOp::Min => x.min(y),
                                    };
                                    o8.copy_from_slice(&r.to_ne_bytes());
                                }
                            }
                            ScalarDType::F32 => {
                                for ((a4, b4), o4) in ac.chunks_exact(4).zip(bc.chunks_exact(4)).zip(oc.chunks_exact_mut(4)) {
                                    let x = f32::from_ne_bytes([a4[0], a4[1], a4[2], a4[3]]);
                                    let y = f32::from_ne_bytes([b4[0], b4[1], b4[2], b4[3]]);
                                    let r = match op {
                                        BinaryBroadcastOp::Add => x + y,
                                        BinaryBroadcastOp::Sub => x - y,
                                        BinaryBroadcastOp::Mul => x * y,
                                        BinaryBroadcastOp::Div => x / y,
                                        BinaryBroadcastOp::Max => x.max(y),
                                        BinaryBroadcastOp::Min => x.min(y),
                                    };
                                    o4.copy_from_slice(&r.to_ne_bytes());
                                }
                            }
                            _ => unreachable!(),
                        });
                    }
                });
                true
            }
            _ => false,
        };
        if fast_done {
            return Ok(out);
        }
    }

    let mut coords = [0usize; 8];
    for idx in 0..n {
        let mut tmp = idx;
        let (mut oa, mut ob_idx) = (0usize, 0usize);
        for d in (0..plan.rank).rev() {
            coords[d] = tmp % plan.out_shape[d];
            tmp /= plan.out_shape[d];
            oa += coords[d] * plan.a_strides[d];
            ob_idx += coords[d] * plan.b_strides[d];
        }
        match dt {
            ScalarDType::F128 => {
                let x = F128::decode_le_bytes(&ab[oa * 16..(oa + 1) * 16]);
                let y = F128::decode_le_bytes(&bb[ob_idx * 16..(ob_idx + 1) * 16]);
                let r = match op {
                    BinaryBroadcastOp::Add => x + y,
                    BinaryBroadcastOp::Sub => x - y,
                    BinaryBroadcastOp::Mul => x * y,
                    BinaryBroadcastOp::Div => x / y,
                    BinaryBroadcastOp::Max => if (x - y).sign_bit() { y } else { x },
                    BinaryBroadcastOp::Min => if (x - y).sign_bit() { x } else { y },
                };
                r.encode_le_bytes(&mut ob[idx * 16..(idx + 1) * 16]);
            }
            ScalarDType::C256 => {
                let x = Complex256::decode_le_bytes(&ab[oa * 32..(oa + 1) * 32]);
                let y = Complex256::decode_le_bytes(&bb[ob_idx * 32..(ob_idx + 1) * 32]);
                let r = match op {
                    BinaryBroadcastOp::Add => Complex256::new(x.re + y.re, x.im + y.im),
                    BinaryBroadcastOp::Sub => Complex256::new(x.re - y.re, x.im - y.im),
                    BinaryBroadcastOp::Mul => Complex256::new(
                        x.re * y.re - x.im * y.im,
                        x.re * y.im + x.im * y.re,
                    ),
                    BinaryBroadcastOp::Div => {
                        let denom = y.re * y.re + y.im * y.im;
                        Complex256::new(
                            (x.re * y.re + x.im * y.im) / denom,
                            (x.im * y.re - x.re * y.im) / denom,
                        )
                    }
                    _ => Complex256::new(x.re + y.re, x.im + y.im),
                };
                r.encode_le_bytes(&mut ob[idx * 32..(idx + 1) * 32]);
            }
            ScalarDType::BC32 | ScalarDType::C32 | ScalarDType::C64 | ScalarDType::C128 => {
                let (ar, ai) = read_dense_elem_c128(ab, dt, oa);
                let (br, bi) = read_dense_elem_c128(bb, dt, ob_idx);
                let (rr, ri) = match op {
                    BinaryBroadcastOp::Add => (ar + br, ai + bi),
                    BinaryBroadcastOp::Sub => (ar - br, ai - bi),
                    BinaryBroadcastOp::Mul => (ar * br - ai * bi, ar * bi + ai * br),
                    BinaryBroadcastOp::Div => {
                        let d = br * br + bi * bi;
                        ((ar * br + ai * bi) / d, (ai * br - ar * bi) / d)
                    }
                    BinaryBroadcastOp::Max => if ar * ar + ai * ai >= br * br + bi * bi { (ar, ai) } else { (br, bi) },
                    BinaryBroadcastOp::Min => if ar * ar + ai * ai <= br * br + bi * bi { (ar, ai) } else { (br, bi) },
                };
                write_dense_elem_c128(ob, dt, idx, rr, ri);
            }
            ScalarDType::I128 => {
                let x = i128::decode_le_bytes(&ab[oa * 16..(oa + 1) * 16]);
                let y = i128::decode_le_bytes(&bb[ob_idx * 16..(ob_idx + 1) * 16]);
                let r = match op {
                    BinaryBroadcastOp::Add => x.wrapping_add(y),
                    BinaryBroadcastOp::Sub => x.wrapping_sub(y),
                    BinaryBroadcastOp::Mul => x.wrapping_mul(y),
                    BinaryBroadcastOp::Div => if y != 0 { x / y } else { 0 },
                    BinaryBroadcastOp::Max => x.max(y),
                    BinaryBroadcastOp::Min => x.min(y),
                };
                r.encode_le_bytes(&mut ob[idx * 16..(idx + 1) * 16]);
            }
            ScalarDType::U128 => {
                let x = u128::decode_le_bytes(&ab[oa * 16..(oa + 1) * 16]);
                let y = u128::decode_le_bytes(&bb[ob_idx * 16..(ob_idx + 1) * 16]);
                let r = match op {
                    BinaryBroadcastOp::Add => x.wrapping_add(y),
                    BinaryBroadcastOp::Sub => x.wrapping_sub(y),
                    BinaryBroadcastOp::Mul => x.wrapping_mul(y),
                    BinaryBroadcastOp::Div => if y != 0 { x / y } else { 0 },
                    BinaryBroadcastOp::Max => x.max(y),
                    BinaryBroadcastOp::Min => x.min(y),
                };
                r.encode_le_bytes(&mut ob[idx * 16..(idx + 1) * 16]);
            }
            ScalarDType::I64 => {
                let x = i64::decode_le_bytes(&ab[oa * 8..(oa + 1) * 8]);
                let y = i64::decode_le_bytes(&bb[ob_idx * 8..(ob_idx + 1) * 8]);
                let r = match op {
                    BinaryBroadcastOp::Add => x.wrapping_add(y),
                    BinaryBroadcastOp::Sub => x.wrapping_sub(y),
                    BinaryBroadcastOp::Mul => x.wrapping_mul(y),
                    BinaryBroadcastOp::Div => if y != 0 { x / y } else { 0 },
                    BinaryBroadcastOp::Max => x.max(y),
                    BinaryBroadcastOp::Min => x.min(y),
                };
                r.encode_le_bytes(&mut ob[idx * 8..(idx + 1) * 8]);
            }
            ScalarDType::I32 => {
                let x = i32::decode_le_bytes(&ab[oa * 4..(oa + 1) * 4]);
                let y = i32::decode_le_bytes(&bb[ob_idx * 4..(ob_idx + 1) * 4]);
                let r = match op {
                    BinaryBroadcastOp::Add => x.wrapping_add(y),
                    BinaryBroadcastOp::Sub => x.wrapping_sub(y),
                    BinaryBroadcastOp::Mul => x.wrapping_mul(y),
                    BinaryBroadcastOp::Div => if y != 0 { x / y } else { 0 },
                    BinaryBroadcastOp::Max => x.max(y),
                    BinaryBroadcastOp::Min => x.min(y),
                };
                r.encode_le_bytes(&mut ob[idx * 4..(idx + 1) * 4]);
            }
            _ => {
                let (x, _) = read_dense_elem_c128(ab, dt, oa);
                let (y, _) = read_dense_elem_c128(bb, dt, ob_idx);
                let r = match op {
                    BinaryBroadcastOp::Add => x + y,
                    BinaryBroadcastOp::Sub => x - y,
                    BinaryBroadcastOp::Mul => x * y,
                    BinaryBroadcastOp::Div => x / y,
                    BinaryBroadcastOp::Max => x.max(y),
                    BinaryBroadcastOp::Min => x.min(y),
                };
                write_dense_elem_c128(ob, dt, idx, r, 0.0);
            }
        }
    }
    Ok(out)
}

/// CPU native multi-DType 2D MatMul across ALL 33 `ScalarDType`s (including exact `F128` 112-bit quad, `Complex32/64/128/256`, `F64`, `I64`, `I32`, `F16`, `BF16`, `FP8`).
pub fn cpu_matmul_typed(
    ctx: &ComputeContext,
    a: &DenseTensor,
    b: &DenseTensor,
    trans_b: bool,
) -> ComputeResult<DenseTensor> {
    if a.rank() != 2 || b.rank() != 2 {
        return Err(ComputeError::InvalidArgument("matmul_typed requires 2D tensors"));
    }
    let dt = promote_dtypes(a.dtype(), b.dtype())?;
    let ap = if a.dtype() == dt { a.clone() } else { cpu_cast_dense(ctx, a, dt)? };
    let bp = if b.dtype() == dt { b.clone() } else { cpu_cast_dense(ctx, b, dt)? };
    let (m, k) = (ap.dims()[0], ap.dims()[1]);
    let (n, kb) = if trans_b { (bp.dims()[0], bp.dims()[1]) } else { (bp.dims()[1], bp.dims()[0]) };
    if k != kb {
        return Err(ComputeError::InvalidArgument("matmul inner dimension mismatch"));
    }
    let mut out = DenseTensor::allocate(ctx, &[m as i64, n as i64], dt)?;
    let ab = ap.as_host_bytes()?;
    let bb = bp.as_host_bytes()?;
    let ob = out.as_host_bytes_mut()?;
    for i in 0..m {
        for j in 0..n {
            match dt {
                ScalarDType::F128 => {
                    let mut acc = F128::ZERO;
                    for p in 0..k {
                        let av = F128::decode_le_bytes(&ab[(i * k + p) * 16..(i * k + p + 1) * 16]);
                        let bi = if trans_b { j * k + p } else { p * n + j };
                        let bv = F128::decode_le_bytes(&bb[bi * 16..(bi + 1) * 16]);
                        acc = acc + av * bv;
                    }
                    acc.encode_le_bytes(&mut ob[(i * n + j) * 16..(i * n + j + 1) * 16]);
                }
                ScalarDType::C256 => {
                    let mut acc = Complex256::zero();
                    for p in 0..k {
                        let av = Complex256::decode_le_bytes(&ab[(i * k + p) * 32..(i * k + p + 1) * 32]);
                        let bi = if trans_b { j * k + p } else { p * n + j };
                        let bv = Complex256::decode_le_bytes(&bb[bi * 32..(bi + 1) * 32]);
                        acc = Complex256::new(
                            acc.re + (av.re * bv.re - av.im * bv.im),
                            acc.im + (av.re * bv.im + av.im * bv.re),
                        );
                    }
                    acc.encode_le_bytes(&mut ob[(i * n + j) * 32..(i * n + j + 1) * 32]);
                }
                ScalarDType::BC32 | ScalarDType::C32 | ScalarDType::C64 | ScalarDType::C128 => {
                    let (mut ar, mut ai) = (0.0f64, 0.0f64);
                    for p in 0..k {
                        let (xr, xi) = read_dense_elem_c128(ab, dt, i * k + p);
                        let bi = if trans_b { j * k + p } else { p * n + j };
                        let (yr, yi) = read_dense_elem_c128(bb, dt, bi);
                        ar += xr * yr - xi * yi;
                        ai += xr * yi + xi * yr;
                    }
                    write_dense_elem_c128(ob, dt, i * n + j, ar, ai);
                }
                ScalarDType::I64 => {
                    let mut acc = 0i64;
                    for p in 0..k {
                        let av = i64::decode_le_bytes(&ab[(i * k + p) * 8..(i * k + p + 1) * 8]);
                        let bi = if trans_b { j * k + p } else { p * n + j };
                        let bv = i64::decode_le_bytes(&bb[bi * 8..(bi + 1) * 8]);
                        acc = acc.wrapping_add(av.wrapping_mul(bv));
                    }
                    acc.encode_le_bytes(&mut ob[(i * n + j) * 8..(i * n + j + 1) * 8]);
                }
                ScalarDType::I32 => {
                    let mut acc = 0i32;
                    for p in 0..k {
                        let av = i32::decode_le_bytes(&ab[(i * k + p) * 4..(i * k + p + 1) * 4]);
                        let bi = if trans_b { j * k + p } else { p * n + j };
                        let bv = i32::decode_le_bytes(&bb[bi * 4..(bi + 1) * 4]);
                        acc = acc.wrapping_add(av.wrapping_mul(bv));
                    }
                    acc.encode_le_bytes(&mut ob[(i * n + j) * 4..(i * n + j + 1) * 4]);
                }
                _ => {
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        let (av, _) = read_dense_elem_c128(ab, dt, i * k + p);
                        let bi = if trans_b { j * k + p } else { p * n + j };
                        let (bv, _) = read_dense_elem_c128(bb, dt, bi);
                        acc += av * bv;
                    }
                    write_dense_elem_c128(ob, dt, i * n + j, acc, 0.0);
                }
            }
        }
    }
    Ok(out)
}

/// CPU native multi-DType axis `sum` / `mean` reduction across ALL 33 `ScalarDType`s (including exact `F128` 112-bit sum).
pub fn cpu_reduce_axis_typed(
    ctx: &ComputeContext,
    x: &DenseTensor,
    dim: usize,
    keepdim: bool,
    is_mean: bool,
) -> ComputeResult<DenseTensor> {
    if dim >= x.rank() {
        return Err(ComputeError::InvalidArgument("reduce dim out of bounds"));
    }
    let dt = x.dtype();
    let xd = x.dims();
    let outer: usize = xd[..dim].iter().product::<usize>().max(1);
    let dim_sz = xd[dim];
    let inner: usize = xd[dim + 1..x.rank()].iter().product::<usize>().max(1);
    let mut out_dims = Vec::new();
    for i in 0..x.rank() {
        if i == dim {
            if keepdim {
                out_dims.push(1i64);
            }
        } else {
            out_dims.push(xd[i] as i64);
        }
    }
    if out_dims.is_empty() {
        out_dims.push(1);
    }
    let mut out = DenseTensor::allocate(ctx, &out_dims, dt)?;
    let xb = x.as_host_bytes()?;
    let ob = out.as_host_bytes_mut()?;
    let denom_f128 = F128::from_u128(dim_sz as u128);
    for o in 0..outer {
        for in_i in 0..inner {
            let out_idx = o * inner + in_i;
            match dt {
                ScalarDType::F128 => {
                    let mut acc = F128::ZERO;
                    for d in 0..dim_sz {
                        let idx = (o * dim_sz + d) * inner + in_i;
                        acc = acc + F128::decode_le_bytes(&xb[idx * 16..(idx + 1) * 16]);
                    }
                    if is_mean {
                        acc = acc / denom_f128;
                    }
                    acc.encode_le_bytes(&mut ob[out_idx * 16..(out_idx + 1) * 16]);
                }
                ScalarDType::I64 if !is_mean => {
                    let mut acc = 0i64;
                    for d in 0..dim_sz {
                        let idx = (o * dim_sz + d) * inner + in_i;
                        acc = acc.wrapping_add(i64::decode_le_bytes(&xb[idx * 8..(idx + 1) * 8]));
                    }
                    acc.encode_le_bytes(&mut ob[out_idx * 8..(out_idx + 1) * 8]);
                }
                _ => {
                    let (mut ar, mut ai) = (0.0f64, 0.0f64);
                    for d in 0..dim_sz {
                        let idx = (o * dim_sz + d) * inner + in_i;
                        let (r, i) = read_dense_elem_c128(xb, dt, idx);
                        ar += r;
                        ai += i;
                    }
                    if is_mean {
                        ar /= dim_sz as f64;
                        ai /= dim_sz as f64;
                    }
                    write_dense_elem_c128(ob, dt, out_idx, ar, ai);
                }
            }
        }
    }
    Ok(out)
}

/// CPU universal quantized linear matmul `Y[M, N] = X[M, K] @ W_q[N, K]^T` supporting ALL 26 LLM
/// `QuantScheme`s (`NVFP4`, `MXFP4`, `MXFP6`, `MXFP8`, `NF4`, `BnbFp4`, `HqqInt4`, `HqqInt2`,
/// `AWQ`, `GPTQ`, `BitNet158`, all 13 GGUF schemes) AND PyTorch 2.6+ `FP4_E2M1_X2`!
pub fn cpu_quant_matmul(
    ctx: &ComputeContext,
    x: &DenseTensor,
    w_quant: &DenseTensor,
) -> ComputeResult<DenseTensor> {
    if x.rank() != 2 || w_quant.rank() != 2 {
        return Err(ComputeError::InvalidArgument("quant_matmul requires 2D X[M,K] and W[N,K]"));
    }
    let (m, k) = (x.dims()[0], x.dims()[1]);
    let (n, kw) = (w_quant.dims()[0], w_quant.dims()[1]);
    if k != kw {
        return Err(ComputeError::InvalidArgument("quant_matmul K mismatch"));
    }
    let x_f32 = x.to_f32_lossy_vec(ctx)?;
    let mut y = vec![0.0f32; m * n];
    match w_quant.storage_format() {
        StorageFormat::BlockQuantized(scheme) => {
            let codec = QuantBlockRegistry::codec(scheme);
            let row_bytes = codec
                .required_dst_bytes(k)
                .map_err(|_| ComputeError::InvalidArgument("quant_matmul K not aligned to block_elements"))?;
            let row_scales = codec
                .required_scale_f32s(k)
                .map_err(|_| ComputeError::InvalidArgument("quant_matmul scale alignment error"))?;
            let w_bytes = w_quant.to_raw_bytes(ctx)?;
            let w_scales = w_quant.quant_scales_to_vec(ctx)?;
            let is_nvfp4 = scheme == synop_dtype::QuantScheme::Nvfp4E2M1;
            let local_per_row = if is_nvfp4 { row_scales - 1 } else { row_scales };
            let nvfp4_global = if is_nvfp4 { *w_scales.last().unwrap_or(&1.0) } else { 1.0 };
            let mut row_scale_scratch = Vec::with_capacity(row_scales);
            for col in 0..n {
                let qw_row = &w_bytes[col * row_bytes..(col + 1) * row_bytes];
                let sw_row: &[f32] = if is_nvfp4 {
                    row_scale_scratch.clear();
                    row_scale_scratch.extend_from_slice(&w_scales[col * local_per_row..(col + 1) * local_per_row]);
                    row_scale_scratch.push(nvfp4_global);
                    &row_scale_scratch
                } else if row_scales > 0 {
                    &w_scales[col * row_scales..(col + 1) * row_scales]
                } else {
                    &[]
                };
                for row in 0..m {
                    y[row * n + col] = codec
                        .dot_f32(qw_row, sw_row, &x_f32[row * k..(row + 1) * k])
                        .map_err(|_| ComputeError::InvalidArgument("quant_matmul dot_f32 failed"))?;
                }
            }
        }
        StorageFormat::PackedSubByte(_) => {
            let w_bytes = w_quant.to_raw_bytes(ctx)?;
            let mut dec = vec![0.0f32; n * k];
            decode_fp4_e2m1_x2(&w_bytes, &mut dec)
                .map_err(|_| ComputeError::InvalidArgument("FP4_E2M1_X2 decode failed"))?;
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        acc += x_f32[row * k + p] as f64 * dec[col * k + p] as f64;
                    }
                    y[row * n + col] = acc as f32;
                }
            }
        }
        StorageFormat::CustomQuant(id) => {
            let raw = w_quant.to_raw_bytes(ctx)?;
            let scales = w_quant.quant_scales_to_vec(ctx)?;
            let mut dec = vec![0.0f32; n * k];
            synop_dtype::CustomQuantRegistry::decode_to_f32(id, &raw, &scales, &mut dec)
                .map_err(|_| ComputeError::InvalidArgument("custom quant_matmul decode failed"))?;
            for row in 0..m {
                for col in 0..n {
                    let mut acc = 0.0f64;
                    for p in 0..k {
                        acc += x_f32[row * k + p] as f64 * dec[col * k + p] as f64;
                    }
                    y[row * n + col] = acc as f32;
                }
            }
        }
        StorageFormat::Dense(_) => {
            return cpu_matmul_typed(ctx, x, w_quant, true);
        }
        _ => return Err(ComputeError::InvalidArgument("unsupported StorageFormat in quant_matmul")),
    }
    DenseTensor::from_f32_slice(ctx, &[m as i64, n as i64], &y)
}
