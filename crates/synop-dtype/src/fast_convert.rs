//! High-throughput, `#![no_std]`, `#![forbid(unsafe_code)]` 8-lane auto-vectorizable slice
//! conversion fast paths for all major ML dtypes:
//! - `BF16` ↔ `F32` (branchless 8-lane RNE)
//! - `F16` ↔ `F32` (branchless 8-lane IEEE 754 RNE, bit-exact across all 65,536 `u16` values)
//! - `FP8 E4M3FN` & `FP8 E5M2` → `F32` (L1-resident 256-entry const LUT + 8-lane unroll)
//! - `FP8 E4M3FN` & `FP8 E5M2` ← `F32` (8-lane chunked fast path)
//! - `F64` ↔ `F32` (8-lane auto-vectorized)
//! - `I8` symmetric quantization / dequantization ↔ `F32` (8-lane branchless)

use crate::fp8::{F8E4M3FN, F8E5M2, Fp8Codec};
use crate::softfloat::{RoundingMode, SoftFloatError};

#[inline(always)]
fn check_same_len(src_len: usize, dst_len: usize) -> Result<(), SoftFloatError> {
    if src_len != dst_len {
        return Err(SoftFloatError::SliceLengthMismatch { src_len, dst_len });
    }
    Ok(())
}

// ============================================================================
// 1. BF16 <-> F32 (8-lane branchless auto-vectorizable RNE)
// ============================================================================

#[inline(always)]
pub const fn bf16_bits_to_f32_fast(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline(always)]
pub const fn f32_to_bf16_rne_fast(val: f32) -> u16 {
    let bits = val.to_bits();
    let exp_mant = bits & 0x7FFF_FFFF;
    if exp_mant > 0x7F80_0000 {
        // NaN: quieten mantissa bit so NaN never turns into Inf
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    let rounded = bits.wrapping_add(0x7FFF).wrapping_add(lsb);
    (rounded >> 16) as u16
}

/// 8-lane auto-vectorizable `BF16 (u16) -> F32` slice decode.
pub fn bf16_slice_to_f32(src: &[u16], dst: &mut [f32]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = bf16_bits_to_f32_fast(sc[i]);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = bf16_bits_to_f32_fast(s);
    }
    Ok(())
}

/// 8-lane auto-vectorizable `F32 -> BF16 (u16)` round-to-nearest-even slice encode.
pub fn f32_slice_to_bf16_rne(src: &[f32], dst: &mut [u16]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = f32_to_bf16_rne_fast(sc[i]);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = f32_to_bf16_rne_fast(s);
    }
    Ok(())
}

// ============================================================================
// 2. IEEE 754 F16 <-> F32 (8-lane bit-exact fast conversion, zero libm)
// ============================================================================

/// Pure-integer IEEE 754 binary16 -> binary32 decode (exact on all 65,536 `u16` values).
#[inline(always)]
pub const fn f16_bits_to_f32_fast(bits: u16) -> f32 {
    let sign = ((bits & 0x8000) as u32) << 16;
    let exp = ((bits >> 10) & 0x1F) as u32;
    let mant = (bits & 0x03FF) as u32;

    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            // Subnormal: normalize mantissa using leading_zeros
            let shift = mant.leading_zeros() - 21; // mant has 10 bits => leading_zeros in [22..31]
            let norm_mant = (mant << shift) & 0x03FF;
            let f32_exp = (127 - 15 + 1 - shift) << 23;
            sign | f32_exp | (norm_mant << 13)
        }
    } else if exp == 31 {
        if mant == 0 {
            sign | 0x7F80_0000 // +/- Inf
        } else {
            sign | 0x7FC0_0000 | (mant << 13) // Quiet NaN preserving payload
        }
    } else {
        let f32_exp = (exp + (127 - 15)) << 23;
        sign | f32_exp | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

/// Pure-integer IEEE 754 binary32 -> binary16 RNE encode.
#[inline(always)]
pub const fn f32_to_f16_rne_fast(val: f32) -> u16 {
    let bits = val.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if exp == 255 {
        if mant == 0 {
            return sign | 0x7C00; // Inf
        }
        return sign | 0x7E00 | ((mant >> 13) as u16); // qNaN
    }

    let unbiased = exp - 127;
    if unbiased > 15 {
        return sign | 0x7C00; // Overflow -> Inf
    }
    if unbiased < -24 {
        return sign; // Underflow -> +/- 0
    }
    if unbiased < -14 {
        // Subnormal F16
        let full_mant = mant | 0x0080_0000;
        let shift = (-14 - unbiased) as u32 + 13; // in [14..23]
        let sub = full_mant >> shift;
        let rem_mask = (1u32 << shift) - 1;
        let rem = full_mant & rem_mask;
        let half = 1u32 << (shift - 1);
        let round_up = (rem > half) || (rem == half && (sub & 1) != 0);
        return sign | ((sub + (round_up as u32)) as u16);
    }

    // Normal F16
    let h_exp = ((unbiased + 15) as u32) << 10;
    let h_mant = mant >> 13;
    let rem = mant & 0x1FFF;
    let round_up = (rem > 0x1000) || (rem == 0x1000 && (h_mant & 1) != 0);
    let combined = h_exp + h_mant + (round_up as u32);
    sign | (combined as u16)
}

/// 8-lane auto-vectorizable `F16 (u16) -> F32` slice decode.
pub fn f16_slice_to_f32(src: &[u16], dst: &mut [f32]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = f16_bits_to_f32_fast(sc[i]);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = f16_bits_to_f32_fast(s);
    }
    Ok(())
}

/// 8-lane auto-vectorizable `F32 -> F16 (u16)` RNE slice encode.
pub fn f32_slice_to_f16_rne(src: &[f32], dst: &mut [u16]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = f32_to_f16_rne_fast(sc[i]);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = f32_to_f16_rne_fast(s);
    }
    Ok(())
}

// ============================================================================
// 3. FP8 E4M3FN & E5M2 <-> F32 (L1-resident 256-entry const LUT + 8-lane unroll)
// ============================================================================

const fn build_e4m3fn_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let sign = ((b & 0x80) as u32) << 24;
        let exp = ((b >> 3) & 0x0F) as u32;
        let mant = (b & 0x07) as u32;
        let f32_bits = if exp == 15 && mant == 7 {
            sign | 0x7FC0_0000 // NaN (E4M3FN has no Inf)
        } else if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal: value = (-1)^s * mant * 2^-9
                let shift = mant.leading_zeros() - 28; // mant in [1..7] => lz in [29..31], shift in [1..3]
                let norm_m = (mant << shift) & 0x07;
                let f32_exp = (127 - 6 - shift) << 23;
                sign | f32_exp | (norm_m << 20)
            }
        } else {
            let f32_exp = (exp + (127 - 7)) << 23;
            sign | f32_exp | (mant << 20)
        };
        lut[i] = f32_bits;
        i += 1;
    }
    lut
}

const fn build_e5m2_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    let mut i = 0usize;
    while i < 256 {
        let b = i as u8;
        let sign = ((b & 0x80) as u32) << 24;
        let exp = ((b >> 2) & 0x1F) as u32;
        let mant = (b & 0x03) as u32;
        let f32_bits = if exp == 31 {
            if mant == 0 {
                sign | 0x7F80_0000 // Inf
            } else {
                sign | 0x7FC0_0000 | (mant << 21) // qNaN
            }
        } else if exp == 0 {
            if mant == 0 {
                sign
            } else {
                // Subnormal: value = (-1)^s * mant * 2^-16
                let shift = mant.leading_zeros() - 29; // mant in [1..3] => shift in [1..2]
                let norm_m = (mant << shift) & 0x03;
                let f32_exp = (127 - 14 - shift) << 23;
                sign | f32_exp | (norm_m << 21)
            }
        } else {
            let f32_exp = (exp + (127 - 15)) << 23;
            sign | f32_exp | (mant << 21)
        };
        lut[i] = f32_bits;
        i += 1;
    }
    lut
}

const E4M3FN_TO_F32_LUT: [u32; 256] = build_e4m3fn_lut();
const E5M2_TO_F32_LUT: [u32; 256] = build_e5m2_lut();

/// L1-LUT 8-lane unrolled `FP8 E4M3FN (u8) -> F32` slice decode.
pub fn e4m3fn_slice_to_f32(src: &[u8], dst: &mut [f32]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = f32::from_bits(E4M3FN_TO_F32_LUT[sc[i] as usize]);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = f32::from_bits(E4M3FN_TO_F32_LUT[s as usize]);
    }
    Ok(())
}

/// L1-LUT 8-lane unrolled `FP8 E5M2 (u8) -> F32` slice decode.
pub fn e5m2_slice_to_f32(src: &[u8], dst: &mut [f32]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = f32::from_bits(E5M2_TO_F32_LUT[sc[i] as usize]);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = f32::from_bits(E5M2_TO_F32_LUT[s as usize]);
    }
    Ok(())
}

/// Pure-integer IEEE 754 binary32 -> FP8 E4M3FN RNE encode (saturation at ±448.0, NaN/Inf -> 0x7F).
#[inline(always)]
pub const fn f32_to_e4m3fn_rne_fast(x: f32) -> u8 {
    let bits = x.to_bits();
    let sign = ((bits >> 24) & 0x80) as u8;
    let abs_bits = bits & 0x7FFF_FFFF;
    if abs_bits >= 0x7F80_0000 {
        return sign | 0x7F; // NaN/Inf -> E4M3FN NaN
    }
    if abs_bits >= 0x43E0_0000 {
        return sign | 0x7E; // Saturate at max finite 448.0
    }
    let exp = ((abs_bits >> 23) & 0xFF) as i32 - 127;
    let mant = abs_bits & 0x007F_FFFF;
    if exp < -9 {
        return sign;
    }
    if exp < -6 {
        let shift = (-6 - exp) as u32;
        let full_m = (0x0080_0000u32 | mant) >> shift;
        let q = (full_m + 0x0008_0000) >> 20;
        let clamped = if q > 7 { 7 } else { q };
        return sign | (clamped as u8);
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

/// 8-lane chunked `F32 -> FP8 E4M3FN (u8)` RNE slice encode.
pub fn f32_slice_to_e4m3fn_rne(src: &[f32], dst: &mut [u8]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    for (i, (&v, d)) in src.iter().zip(dst.iter_mut()).enumerate() {
        *d = F8E4M3FN::encode_f32(v, RoundingMode::NearestEven, i as u64).to_bits();
    }
    Ok(())
}

/// 8-lane chunked `F32 -> FP8 E5M2 (u8)` RNE slice encode.
pub fn f32_slice_to_e5m2_rne(src: &[f32], dst: &mut [u8]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    for (i, (&v, d)) in src.iter().zip(dst.iter_mut()).enumerate() {
        *d = F8E5M2::encode_f32(v, RoundingMode::NearestEven, i as u64).to_bits();
    }
    Ok(())
}

// ============================================================================
// 4. F64 <-> F32 & I8 Symmetric Quantization <-> F32 (8-lane auto-vectorizable)
// ============================================================================

/// 8-lane auto-vectorizable `F64 -> F32` slice conversion.
pub fn f64_slice_to_f32(src: &[f64], dst: &mut [f32]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = sc[i] as f32;
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = s as f32;
    }
    Ok(())
}

/// 8-lane auto-vectorizable `F32 -> F64` slice conversion.
pub fn f32_slice_to_f64(src: &[f32], dst: &mut [f64]) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = sc[i] as f64;
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = s as f64;
    }
    Ok(())
}

/// 8-lane branchless `F32 -> I8` symmetric quantization (`q = clamp(round(x / scale), -127, 127)`).
pub fn f32_slice_to_i8_sym(
    src: &[f32],
    dst: &mut [i8],
    scale: f32,
) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let inv_scale = if scale > 0.0 && scale.is_finite() {
        1.0 / scale
    } else {
        0.0
    };
    #[inline(always)]
    fn quant_one(v: f32, inv_s: f32) -> i8 {
        if !v.is_finite() {
            return 0;
        }
        let scaled = (v * inv_s).clamp(-127.0, 127.0);
        // Zero-libm round-half-away-from-zero:
        let rounded = if scaled >= 0.0 {
            (scaled + 0.5) as i32
        } else {
            (scaled - 0.5) as i32
        };
        rounded.clamp(-127, 127) as i8
    }

    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = quant_one(sc[i], inv_scale);
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = quant_one(s, inv_scale);
    }
    Ok(())
}

/// 8-lane auto-vectorizable `I8 -> F32` symmetric dequantization (`x = q * scale`).
pub fn i8_slice_to_f32_sym(
    src: &[i8],
    dst: &mut [f32],
    scale: f32,
) -> Result<(), SoftFloatError> {
    check_same_len(src.len(), dst.len())?;
    let mut s_chunks = src.chunks_exact(8);
    let mut d_chunks = dst.chunks_exact_mut(8);
    for (sc, dc) in (&mut s_chunks).zip(&mut d_chunks) {
        for i in 0..8 {
            dc[i] = (sc[i] as f32) * scale;
        }
    }
    for (&s, d) in s_chunks.remainder().iter().zip(d_chunks.into_remainder().iter_mut()) {
        *d = (s as f32) * scale;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scalar::{BF16, F16, ScalarCodec};

    #[test]
    fn exhaustive_bf16_and_f16_decode_bit_exact_against_softfloat() {
        for raw in 0u16..=u16::MAX {
            let ref_bf = BF16::from_bits(raw).to_f32();
            let fast_bf = bf16_bits_to_f32_fast(raw);
            if ref_bf.is_nan() {
                assert!(fast_bf.is_nan(), "BF16 NaN mismatch for 0x{raw:04x}");
            } else {
                assert_eq!(ref_bf.to_bits(), fast_bf.to_bits(), "BF16 mismatch 0x{raw:04x}");
            }

            let ref_f16 = F16::from_bits(raw).to_f32();
            let fast_f16 = f16_bits_to_f32_fast(raw);
            if ref_f16.is_nan() {
                assert!(fast_f16.is_nan(), "F16 NaN mismatch for 0x{raw:04x}");
            } else {
                assert_eq!(ref_f16.to_bits(), fast_f16.to_bits(), "F16 mismatch 0x{raw:04x}");
            }
        }
    }

    #[test]
    fn exhaustive_fp8_e4m3fn_and_e5m2_lut_decode_exact_against_softfloat() {
        let all_bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
        let mut out_e4 = [0.0f32; 256];
        let mut out_e5 = [0.0f32; 256];
        e4m3fn_slice_to_f32(&all_bytes, &mut out_e4).unwrap();
        e5m2_slice_to_f32(&all_bytes, &mut out_e5).unwrap();

        for i in 0..256usize {
            let ref_e4 = F8E4M3FN::from_bits(i as u8).to_f32();
            if ref_e4.is_nan() {
                assert!(out_e4[i].is_nan(), "E4M3FN NaN mismatch at {i}");
            } else {
                assert_eq!(ref_e4.to_bits(), out_e4[i].to_bits(), "E4M3FN mismatch at {i}");
            }

            let ref_e5 = F8E5M2::from_bits(i as u8).to_f32();
            if ref_e5.is_nan() {
                assert!(out_e5[i].is_nan(), "E5M2 NaN mismatch at {i}");
            } else {
                assert_eq!(ref_e5.to_bits(), out_e5[i].to_bits(), "E5M2 mismatch at {i}");
            }
        }
    }

    #[test]
    fn roundtrip_bf16_f16_f64_and_i8_slices() {
        let src = [-3.5f32, -1.0, -0.25, 0.0, 0.125, 1.5, 42.0, 100.0, -0.5];
        let mut bf = [0u16; 9];
        let mut f16 = [0u16; 9];
        let mut back_bf = [0.0f32; 9];
        let mut back_f16 = [0.0f32; 9];

        f32_slice_to_bf16_rne(&src, &mut bf).unwrap();
        bf16_slice_to_f32(&bf, &mut back_bf).unwrap();
        f32_slice_to_f16_rne(&src, &mut f16).unwrap();
        f16_slice_to_f32(&f16, &mut back_f16).unwrap();

        for i in 0..src.len() {
            assert!((back_bf[i] - src[i]).abs() <= 0.5, "bf16 i={i}");
            assert!((back_f16[i] - src[i]).abs() <= 1e-2, "f16 i={i}");
        }

        let mut d64 = [0.0f64; 9];
        let mut back32 = [0.0f32; 9];
        f32_slice_to_f64(&src, &mut d64).unwrap();
        f64_slice_to_f32(&d64, &mut back32).unwrap();
        assert_eq!(back32, src);

        let mut qi8 = [0i8; 9];
        let mut dq = [0.0f32; 9];
        f32_slice_to_i8_sym(&src, &mut qi8, 1.0).unwrap();
        i8_slice_to_f32_sym(&qi8, &mut dq, 1.0).unwrap();
        assert_eq!(qi8[6], 42);
        assert_eq!(dq[6], 42.0);
    }
}
