//! Module `008`: 6 OCP MX / NVFP4 ZST codecs, `PackedSubByteCodec`, and `MicroscalingBlockView`.

use core::fmt;

use crate::format::{CompactFloatSpec, StorageFormat};
use crate::fp8::{Fp8Codec, F8E4M3FN, F8E8M0FNU};
use crate::quant::spec::{QuantScheme, ScaleStorageMode};
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};
use crate::scalar::ScalarCodec;
use crate::softfloat::{FloatSpec, GenericSoftFloatEngine, RoundingMode, SoftFloatError};

#[inline(always)]
fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
fn encode_validated(val: f32, spec: FloatSpec, rnd: RoundingMode, idx: u64) -> u8 {
    GenericSoftFloatEngine::encode_validated_f32_bits(spec, val.to_bits(), rnd, idx) as u8
}

#[inline(always)]
fn decode_validated(raw: u8, spec: FloatSpec) -> f32 {
    f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(
        spec,
        raw as u32,
    ))
}

const fn build_lut_16(spec: FloatSpec) -> [f32; 16] {
    let mut lut = [0.0f32; 16];
    let mut i = 0usize;
    while i < 16 {
        lut[i] = f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(
            spec, i as u32,
        ));
        i += 1;
    }
    lut
}

const fn build_lut_64(spec: FloatSpec) -> [f32; 64] {
    let mut lut = [0.0f32; 64];
    let mut i = 0usize;
    while i < 64 {
        lut[i] = f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(
            spec, i as u32,
        ));
        i += 1;
    }
    lut
}

const fn build_lut_256(spec: FloatSpec) -> [f32; 256] {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(
            spec, i as u32,
        ));
        i += 1;
    }
    lut
}

/// Branchless L1-resident decode LUTs derived at compile time from `GenericSoftFloatEngine`.
const FP4_E2M1_LUT: [f32; 16] = build_lut_16(FloatSpec::FP4_E2M1FN);
const FP6_E2M3_LUT: [f32; 64] = build_lut_64(FloatSpec::FP6_E2M3FN);
const FP6_E3M2_LUT: [f32; 64] = build_lut_64(FloatSpec::FP6_E3M2FN);
const FP8_E4M3FN_LUT: [f32; 256] = build_lut_256(FloatSpec::F8_E4M3FN);
const FP8_E5M2_LUT: [f32; 256] = build_lut_256(FloatSpec::F8_E5M2);

#[inline]
fn compute_mx_e8m0_scale(
    blk: &[f32; 32],
    emax_elem: i32,
    ties_away: bool,
    preserve_inf: bool,
) -> F8E8M0FNU {
    let mut amax = 0.0f32;
    let mut has_inf = false;
    for &v in blk {
        if v.is_nan() {
            return F8E8M0FNU::NAN;
        }
        if v.is_infinite() {
            has_inf = true;
            continue;
        }
        let av = f32_abs(v);
        if av > amax {
            amax = av;
        }
    }
    if has_inf {
        return if preserve_inf {
            F8E8M0FNU::MAX // 0xFE (2^127)
        } else {
            F8E8M0FNU::MAX
        };
    }
    if amax == 0.0 {
        return F8E8M0FNU::ZERO_EXPONENT_MIN; // 0x00 (2^-127)
    }
    let bits = amax.to_bits();
    let exp_amax = ((bits >> 23) & 0xFF) as i32 - 127;
    // OCP MX optional ties-away/ceiling bump when mantissa >= 1.5 (upper half of binade).
    let bump = if ties_away && (bits & 0x0040_0000) != 0 {
        1
    } else {
        0
    };
    let target = (exp_amax + bump - emax_elem).clamp(-127, 127) as i16;
    F8E8M0FNU::from_unbiased_exp(target)
}

const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

// ============================================================================
// 1. Mxfp4Codec (0B ZST, E2M1FN, 32 elems / 16B data + 1B E8M0)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Mxfp4Codec;

impl Mxfp4Codec {
    pub const SCHEME: QuantScheme = QuantScheme::Mxfp4E2M1;
    pub const ELEM_SPEC: FloatSpec = FloatSpec::FP4_E2M1FN;
    pub const BLOCK_ELEMS: usize = 32;
    pub const BLOCK_DATA_BYTES: usize = 16;
    pub const EMAX_ELEM: i32 = 2;
    pub const MAX_ELEM_F32: f32 = 6.0;

    pub fn compute_e8m0_scale(blk: &[f32; 32], ties_away: bool) -> F8E8M0FNU {
        compute_mx_e8m0_scale(blk, Self::EMAX_ELEM, ties_away, false)
    }

    pub fn encode_block(
        src: &[f32; 32],
        dst: &mut [u8; 16],
        rnd: RoundingMode,
        idx: u64,
    ) -> F8E8M0FNU {
        let s = Self::compute_e8m0_scale(src, false);
        if s.is_nan() {
            *dst = [0u8; 16];
            return F8E8M0FNU::NAN;
        }
        let inv_s = 1.0 / s.to_f32_pow2();
        for i in 0..16 {
            let q0 = encode_validated(
                src[i * 2] * inv_s,
                Self::ELEM_SPEC,
                rnd,
                idx * 32 + (i * 2) as u64,
            );
            let q1 = encode_validated(
                src[i * 2 + 1] * inv_s,
                Self::ELEM_SPEC,
                rnd,
                idx * 32 + (i * 2 + 1) as u64,
            );
            dst[i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
        }
        s
    }

    #[inline]
    pub fn decode_block(src: &[u8; 16], s: F8E8M0FNU, dst: &mut [f32; 32]) {
        if s.is_nan() {
            let nan = f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
            *dst = [nan; 32];
            return;
        }
        let sf = s.to_f32_pow2();
        for i in 0..16 {
            let b = src[i];
            dst[i * 2] = FP4_E2M1_LUT[(b & 0x0F) as usize] * sf;
            dst[i * 2 + 1] = FP4_E2M1_LUT[(b >> 4) as usize] * sf;
        }
    }

    pub fn encode_blocks(
        src: &[f32],
        d: &mut [u8],
        s: &mut [F8E8M0FNU],
        rnd: RoundingMode,
    ) -> Result<(), MicroscalingError> {
        if src.len() % Self::BLOCK_ELEMS != 0 {
            return Err(MicroscalingError::UnalignedElementCount {
                align_elems: Self::BLOCK_ELEMS,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / Self::BLOCK_ELEMS;
        let exp_d = n_blocks * Self::BLOCK_DATA_BYTES;
        if d.len() != exp_d {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: exp_d,
                actual: d.len(),
            });
        }
        if s.len() != n_blocks {
            return Err(MicroscalingError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: s.len(),
            });
        }
        for b in 0..n_blocks {
            let src_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32 elems");
            let dst_arr: &mut [u8; 16] = (&mut d[b * 16..(b + 1) * 16]).try_into().expect("16B");
            s[b] = Self::encode_block(src_arr, dst_arr, rnd, b as u64);
        }
        Ok(())
    }

    pub fn decode_blocks(
        view: MicroscalingBlockView<'_>,
        dst: &mut [f32],
    ) -> Result<(), MicroscalingError> {
        if view.scheme != Self::SCHEME {
            return Err(MicroscalingError::UnsupportedScheme(view.scheme));
        }
        let expected_elems = view.num_elements();
        if dst.len() != expected_elems {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: expected_elems,
                actual: dst.len(),
            });
        }
        for b in 0..view.num_blocks {
            let blk: &[u8; 16] = view.block_data(b)?.try_into().expect("16B");
            let scale = view.e8m0_scale(b)?;
            let out: &mut [f32; 32] = (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
            Self::decode_block(blk, scale, out);
        }
        Ok(())
    }

    #[inline]
    pub fn dot_f32_block(src: &[u8; 16], s: F8E8M0FNU, rhs: &[f32; 32]) -> f32 {
        if s.is_nan() {
            return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
        }
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for g in 0..8 {
            let b0 = src[g * 2];
            let b1 = src[g * 2 + 1];
            let base = g * 4;
            a0 += FP4_E2M1_LUT[(b0 & 0x0F) as usize] * rhs[base];
            a1 += FP4_E2M1_LUT[(b0 >> 4) as usize] * rhs[base + 1];
            a2 += FP4_E2M1_LUT[(b1 & 0x0F) as usize] * rhs[base + 2];
            a3 += FP4_E2M1_LUT[(b1 >> 4) as usize] * rhs[base + 3];
        }
        ((a0 + a1) + (a2 + a3)) * s.to_f32_pow2()
    }
}

// ============================================================================
// 2. Nvfp4TwoLevelCodec (0B ZST, 16 elems / 8B data + 1B E4M3FN + F32 global)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Nvfp4TwoLevelCodec;

impl Nvfp4TwoLevelCodec {
    pub const SCHEME: QuantScheme = QuantScheme::Nvfp4E2M1;
    pub const ELEM_SPEC: FloatSpec = FloatSpec::FP4_E2M1FN;
    pub const BLOCK_ELEMS: usize = 16;
    pub const BLOCK_DATA_BYTES: usize = 8;
    pub const FP4_MAX: f32 = 6.0;
    pub const E4M3_MAX: f32 = 448.0;
    pub const RANGE: f32 = 2688.0;

    pub fn compute_tensor_scale(src: &[f32]) -> Result<f32, MicroscalingError> {
        let mut amax = 0.0f32;
        for &v in src {
            if !v.is_finite() {
                return Err(MicroscalingError::InvalidTensorScale {
                    scale_bits: v.to_bits(),
                });
            }
            let av = f32_abs(v);
            if av > amax {
                amax = av;
            }
        }
        if amax == 0.0 {
            Ok(1.0)
        } else {
            Ok(amax / Self::RANGE)
        }
    }

    pub fn encode_blocks(
        src: &[f32],
        s_g: Option<f32>,
        d: &mut [u8],
        s: &mut [F8E4M3FN],
        rnd: RoundingMode,
    ) -> Result<f32, MicroscalingError> {
        if src.len() % Self::BLOCK_ELEMS != 0 {
            return Err(MicroscalingError::UnalignedElementCount {
                align_elems: Self::BLOCK_ELEMS,
                actual: src.len(),
            });
        }
        let n_blocks = src.len() / Self::BLOCK_ELEMS;
        let exp_d = n_blocks * Self::BLOCK_DATA_BYTES;
        if d.len() != exp_d {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: exp_d,
                actual: d.len(),
            });
        }
        if s.len() != n_blocks {
            return Err(MicroscalingError::ScaleBufferLenMismatch {
                expected: n_blocks,
                actual: s.len(),
            });
        }
        let s_global = match s_g {
            Some(v) => {
                if !v.is_finite() || v <= 0.0 {
                    return Err(MicroscalingError::InvalidTensorScale {
                        scale_bits: v.to_bits(),
                    });
                }
                v
            }
            None => Self::compute_tensor_scale(src)?,
        };

        for b in 0..n_blocks {
            let chunk = &src[b * 16..(b + 1) * 16];
            let mut blk_amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > blk_amax {
                    blk_amax = av;
                }
            }
            let raw_local = blk_amax / (Self::FP4_MAX * s_global);
            let s_blk = F8E4M3FN::encode_f32(raw_local, RoundingMode::NearestEven, 0);
            s[b] = s_blk;
            let s_eff = s_blk.to_f32() * s_global;
            let inv_eff = if s_eff == 0.0 { 0.0 } else { 1.0 / s_eff };
            for i in 0..8 {
                let q0 = encode_validated(
                    chunk[i * 2] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2) as u64,
                );
                let q1 = encode_validated(
                    chunk[i * 2 + 1] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2 + 1) as u64,
                );
                d[b * 8 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        Ok(s_global)
    }

    #[inline]
    pub fn decode_block(src: &[u8; 8], s_blk: F8E4M3FN, s_g: f32, dst: &mut [f32; 16]) {
        let s_eff = s_blk.to_f32() * s_g;
        for i in 0..8 {
            let byte = src[i];
            dst[i * 2] = FP4_E2M1_LUT[(byte & 0x0F) as usize] * s_eff;
            dst[i * 2 + 1] = FP4_E2M1_LUT[(byte >> 4) as usize] * s_eff;
        }
    }

    pub fn decode_blocks(
        view: MicroscalingBlockView<'_>,
        dst: &mut [f32],
    ) -> Result<(), MicroscalingError> {
        if view.scheme != Self::SCHEME {
            return Err(MicroscalingError::UnsupportedScheme(view.scheme));
        }
        let s_g = view
            .secondary_scale
            .ok_or(MicroscalingError::MissingSecondaryScale {
                scheme: Self::SCHEME,
            })?;
        let expected_elems = view.num_elements();
        if dst.len() != expected_elems {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: expected_elems,
                actual: dst.len(),
            });
        }
        for b in 0..view.num_blocks {
            let blk: &[u8; 8] = view.block_data(b)?.try_into().expect("8B");
            let s_blk = view.e4m3_scale(b)?;
            let out: &mut [f32; 16] = (&mut dst[b * 16..(b + 1) * 16]).try_into().expect("16");
            Self::decode_block(blk, s_blk, s_g, out);
        }
        Ok(())
    }

    #[inline]
    pub fn dot_f32_block(src: &[u8; 8], s_blk: F8E4M3FN, s_g: f32, rhs: &[f32; 16]) -> f32 {
        let s_eff = s_blk.to_f32() * s_g;
        let mut a0 = 0.0f32;
        let mut a1 = 0.0f32;
        let mut a2 = 0.0f32;
        let mut a3 = 0.0f32;
        for g in 0..4 {
            let b0 = src[g * 2];
            let b1 = src[g * 2 + 1];
            let base = g * 4;
            a0 += FP4_E2M1_LUT[(b0 & 0x0F) as usize] * rhs[base];
            a1 += FP4_E2M1_LUT[(b0 >> 4) as usize] * rhs[base + 1];
            a2 += FP4_E2M1_LUT[(b1 & 0x0F) as usize] * rhs[base + 2];
            a3 += FP4_E2M1_LUT[(b1 >> 4) as usize] * rhs[base + 3];
        }
        ((a0 + a1) + (a2 + a3)) * s_eff
    }
}

// ============================================================================
// 3. PackedSubByteCodec (4B repr(transparent) CompactFloatSpec, 1..=7 bits)
// ============================================================================

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PackedSubByteCodec {
    spec: CompactFloatSpec,
}

impl PackedSubByteCodec {
    pub const fn new(spec: CompactFloatSpec) -> Result<Self, MicroscalingError> {
        let bits = spec.total_bits();
        if bits == 0 || bits >= 8 {
            return Err(MicroscalingError::NotSubByteSpec { total_bits: bits });
        }
        Ok(Self { spec })
    }

    pub const fn from_float_spec(spec: FloatSpec) -> Result<Self, MicroscalingError> {
        match CompactFloatSpec::from_spec(spec) {
            Ok(c) => Self::new(c),
            Err(e) => Err(MicroscalingError::InvalidFloatSpec(e)),
        }
    }

    pub const fn compact_spec(self) -> CompactFloatSpec {
        self.spec
    }

    pub const fn float_spec(self) -> FloatSpec {
        self.spec.unpack()
    }

    pub const fn bit_width(self) -> u8 {
        self.spec.total_bits()
    }

    pub const fn group_elements(self) -> usize {
        let w = self.bit_width() as usize;
        8 / gcd_usize(w, 8)
    }

    pub const fn group_bytes(self) -> usize {
        let w = self.bit_width() as usize;
        w / gcd_usize(w, 8)
    }

    pub const fn checked_packed_bytes(self, numel: usize) -> Result<usize, MicroscalingError> {
        let ge = self.group_elements();
        if numel % ge != 0 {
            return Err(MicroscalingError::UnalignedElementCount {
                align_elems: ge,
                actual: numel,
            });
        }
        let groups = numel / ge;
        match groups.checked_mul(self.group_bytes()) {
            Some(b) => Ok(b),
            None => Err(MicroscalingError::ByteSizeOverflow { numel }),
        }
    }

    pub fn read_raw_bits_at(self, src: &[u8], idx: usize) -> Result<u8, MicroscalingError> {
        let w = self.bit_width() as usize;
        let bit_off = idx
            .checked_mul(w)
            .ok_or(MicroscalingError::ByteSizeOverflow { numel: idx })?;
        let byte_idx = bit_off / 8;
        let bit_in_byte = bit_off % 8;
        let mask = ((1u16 << w) - 1) as u8;
        if byte_idx >= src.len() {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: byte_idx + 1,
                actual: src.len(),
            });
        }
        let low = (src[byte_idx] as u16) >> bit_in_byte;
        let combined = if bit_in_byte + w > 8 {
            if byte_idx + 1 >= src.len() {
                return Err(MicroscalingError::DataBufferLenMismatch {
                    expected: byte_idx + 2,
                    actual: src.len(),
                });
            }
            low | ((src[byte_idx + 1] as u16) << (8 - bit_in_byte))
        } else {
            low
        };
        Ok((combined as u8) & mask)
    }

    pub fn write_raw_bits_at(
        self,
        dst: &mut [u8],
        idx: usize,
        raw: u8,
    ) -> Result<(), MicroscalingError> {
        let w = self.bit_width() as usize;
        let bit_off = idx
            .checked_mul(w)
            .ok_or(MicroscalingError::ByteSizeOverflow { numel: idx })?;
        let byte_idx = bit_off / 8;
        let bit_in_byte = bit_off % 8;
        let mask = (1u16 << w) - 1;
        let val = (raw as u16) & mask;
        if byte_idx >= dst.len() {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: byte_idx + 1,
                actual: dst.len(),
            });
        }
        let clear_lo = !(mask << bit_in_byte) as u8;
        dst[byte_idx] = (dst[byte_idx] & clear_lo) | ((val << bit_in_byte) as u8);
        if bit_in_byte + w > 8 {
            if byte_idx + 1 >= dst.len() {
                return Err(MicroscalingError::DataBufferLenMismatch {
                    expected: byte_idx + 2,
                    actual: dst.len(),
                });
            }
            let hi_shift = 8 - bit_in_byte;
            let clear_hi = !(mask >> hi_shift) as u8;
            dst[byte_idx + 1] = (dst[byte_idx + 1] & clear_hi) | ((val >> hi_shift) as u8);
        }
        Ok(())
    }

    pub fn encode_slice(
        self,
        src: &[f32],
        dst: &mut [u8],
        rnd: RoundingMode,
    ) -> Result<(), MicroscalingError> {
        let req = self.checked_packed_bytes(src.len())?;
        if dst.len() != req {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: req,
                actual: dst.len(),
            });
        }
        dst.fill(0);
        let fspec = self.float_spec();
        for (i, &v) in src.iter().enumerate() {
            let bits = encode_validated(v, fspec, rnd, i as u64);
            self.write_raw_bits_at(dst, i, bits)?;
        }
        Ok(())
    }

    pub fn decode_slice(self, src: &[u8], dst: &mut [f32]) -> Result<(), MicroscalingError> {
        let req = self.checked_packed_bytes(dst.len())?;
        if src.len() != req {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: req,
                actual: src.len(),
            });
        }
        let fspec = self.float_spec();
        for (i, out) in dst.iter_mut().enumerate() {
            let raw = self.read_raw_bits_at(src, i)?;
            *out = decode_validated(raw, fspec);
        }
        Ok(())
    }
}

// ============================================================================
// 4 & 5. Mxfp6E2M3Codec & Mxfp6E3M2Codec (0B ZST, 32 elems / 24B + 1B E8M0)
// ============================================================================

macro_rules! impl_mxfp6_codec {
    ($name:ident, $scheme:expr, $spec:expr, $lut:ident, $emax:expr, $max_f32:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $name;

        impl $name {
            pub const SCHEME: QuantScheme = $scheme;
            pub const ELEM_SPEC: FloatSpec = $spec;
            pub const BLOCK_ELEMS: usize = 32;
            pub const BLOCK_DATA_BYTES: usize = 24;
            pub const EMAX_ELEM: i32 = $emax;
            pub const MAX_ELEM_F32: f32 = $max_f32;

            #[inline(always)]
            pub const fn pack_4_to_3(vals: [u8; 4]) -> [u8; 3] {
                let v0 = vals[0] & 0x3F;
                let v1 = vals[1] & 0x3F;
                let v2 = vals[2] & 0x3F;
                let v3 = vals[3] & 0x3F;
                [
                    v0 | ((v1 & 0x03) << 6),
                    (v1 >> 2) | ((v2 & 0x0F) << 4),
                    (v2 >> 4) | (v3 << 2),
                ]
            }

            #[inline(always)]
            pub const fn unpack_3_to_4(bytes: [u8; 3]) -> [u8; 4] {
                let b0 = bytes[0];
                let b1 = bytes[1];
                let b2 = bytes[2];
                [
                    b0 & 0x3F,
                    ((b0 >> 6) | (b1 << 2)) & 0x3F,
                    ((b1 >> 4) | (b2 << 4)) & 0x3F,
                    (b2 >> 2) & 0x3F,
                ]
            }

            pub fn compute_e8m0_scale(blk: &[f32; 32], ties_away: bool) -> F8E8M0FNU {
                compute_mx_e8m0_scale(blk, Self::EMAX_ELEM, ties_away, false)
            }

            pub fn encode_block(
                src: &[f32; 32],
                dst: &mut [u8; 24],
                rnd: RoundingMode,
                idx: u64,
            ) -> F8E8M0FNU {
                let s = Self::compute_e8m0_scale(src, false);
                if s.is_nan() {
                    *dst = [0u8; 24];
                    return F8E8M0FNU::NAN;
                }
                let inv_s = 1.0 / s.to_f32_pow2();
                for g in 0..8 {
                    let mut q = [0u8; 4];
                    for k in 0..4 {
                        let e = g * 4 + k;
                        q[k] = encode_validated(
                            src[e] * inv_s,
                            Self::ELEM_SPEC,
                            rnd,
                            idx * 32 + e as u64,
                        );
                    }
                    let packed = Self::pack_4_to_3(q);
                    dst[g * 3..g * 3 + 3].copy_from_slice(&packed);
                }
                s
            }

            #[inline]
            pub fn decode_block(src: &[u8; 24], s: F8E8M0FNU, dst: &mut [f32; 32]) {
                if s.is_nan() {
                    let nan = f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                    *dst = [nan; 32];
                    return;
                }
                let sf = s.to_f32_pow2();
                for g in 0..8 {
                    let vals = Self::unpack_3_to_4([src[g * 3], src[g * 3 + 1], src[g * 3 + 2]]);
                    let base = g * 4;
                    dst[base] = $lut[vals[0] as usize] * sf;
                    dst[base + 1] = $lut[vals[1] as usize] * sf;
                    dst[base + 2] = $lut[vals[2] as usize] * sf;
                    dst[base + 3] = $lut[vals[3] as usize] * sf;
                }
            }

            pub fn encode_blocks(
                src: &[f32],
                d: &mut [u8],
                s: &mut [F8E8M0FNU],
                rnd: RoundingMode,
            ) -> Result<(), MicroscalingError> {
                if src.len() % Self::BLOCK_ELEMS != 0 {
                    return Err(MicroscalingError::UnalignedElementCount {
                        align_elems: Self::BLOCK_ELEMS,
                        actual: src.len(),
                    });
                }
                let n_blocks = src.len() / Self::BLOCK_ELEMS;
                let exp_d = n_blocks * Self::BLOCK_DATA_BYTES;
                if d.len() != exp_d {
                    return Err(MicroscalingError::DataBufferLenMismatch {
                        expected: exp_d,
                        actual: d.len(),
                    });
                }
                if s.len() != n_blocks {
                    return Err(MicroscalingError::ScaleBufferLenMismatch {
                        expected: n_blocks,
                        actual: s.len(),
                    });
                }
                for b in 0..n_blocks {
                    let src_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32");
                    let dst_arr: &mut [u8; 24] =
                        (&mut d[b * 24..(b + 1) * 24]).try_into().expect("24B");
                    s[b] = Self::encode_block(src_arr, dst_arr, rnd, b as u64);
                }
                Ok(())
            }

            pub fn decode_blocks(
                view: MicroscalingBlockView<'_>,
                dst: &mut [f32],
            ) -> Result<(), MicroscalingError> {
                if view.scheme != Self::SCHEME {
                    return Err(MicroscalingError::UnsupportedScheme(view.scheme));
                }
                let expected_elems = view.num_elements();
                if dst.len() != expected_elems {
                    return Err(MicroscalingError::DataBufferLenMismatch {
                        expected: expected_elems,
                        actual: dst.len(),
                    });
                }
                for b in 0..view.num_blocks {
                    let blk: &[u8; 24] = view.block_data(b)?.try_into().expect("24B");
                    let scale = view.e8m0_scale(b)?;
                    let out: &mut [f32; 32] =
                        (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
                    Self::decode_block(blk, scale, out);
                }
                Ok(())
            }

            #[inline]
            pub fn dot_f32_block(src: &[u8; 24], s: F8E8M0FNU, rhs: &[f32; 32]) -> f32 {
                if s.is_nan() {
                    return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                }
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for g in 0..8 {
                    let vals = Self::unpack_3_to_4([src[g * 3], src[g * 3 + 1], src[g * 3 + 2]]);
                    let base = g * 4;
                    a0 += $lut[vals[0] as usize] * rhs[base];
                    a1 += $lut[vals[1] as usize] * rhs[base + 1];
                    a2 += $lut[vals[2] as usize] * rhs[base + 2];
                    a3 += $lut[vals[3] as usize] * rhs[base + 3];
                }
                ((a0 + a1) + (a2 + a3)) * s.to_f32_pow2()
            }
        }
    };
}

impl_mxfp6_codec!(
    Mxfp6E2M3Codec,
    QuantScheme::Mxfp6E2M3,
    FloatSpec::FP6_E2M3FN,
    FP6_E2M3_LUT,
    2,
    7.5
);
impl_mxfp6_codec!(
    Mxfp6E3M2Codec,
    QuantScheme::Mxfp6E3M2,
    FloatSpec::FP6_E3M2FN,
    FP6_E3M2_LUT,
    4,
    28.0
);

// ============================================================================
// 6 & 7. Mxfp8E4M3Codec & Mxfp8E5M2Codec (0B ZST, 32 elems / 32B + 1B E8M0)
// ============================================================================

macro_rules! impl_mxfp8_codec {
    ($name:ident, $scheme:expr, $spec:expr, $lut:ident, $emax:expr, $max_f32:expr, $preserve_inf:expr) => {
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
        pub struct $name;

        impl $name {
            pub const SCHEME: QuantScheme = $scheme;
            pub const ELEM_SPEC: FloatSpec = $spec;
            pub const BLOCK_ELEMS: usize = 32;
            pub const BLOCK_DATA_BYTES: usize = 32;
            pub const EMAX_ELEM: i32 = $emax;
            pub const MAX_ELEM_F32: f32 = $max_f32;

            pub fn compute_e8m0_scale(blk: &[f32; 32], ties_away: bool) -> F8E8M0FNU {
                compute_mx_e8m0_scale(blk, Self::EMAX_ELEM, ties_away, $preserve_inf)
            }

            pub fn encode_block(
                src: &[f32; 32],
                dst: &mut [u8; 32],
                rnd: RoundingMode,
                idx: u64,
            ) -> F8E8M0FNU {
                let s = Self::compute_e8m0_scale(src, false);
                if s.is_nan() {
                    *dst = [0u8; 32];
                    return F8E8M0FNU::NAN;
                }
                let inv_s = 1.0 / s.to_f32_pow2();
                for i in 0..32 {
                    let scaled = if src[i].is_infinite() {
                        src[i]
                    } else {
                        src[i] * inv_s
                    };
                    dst[i] = encode_validated(scaled, Self::ELEM_SPEC, rnd, idx * 32 + i as u64);
                }
                s
            }

            #[inline]
            pub fn decode_block(src: &[u8; 32], s: F8E8M0FNU, dst: &mut [f32; 32]) {
                if s.is_nan() {
                    let nan = f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                    *dst = [nan; 32];
                    return;
                }
                let sf = s.to_f32_pow2();
                for i in 0..32 {
                    dst[i] = $lut[src[i] as usize] * sf;
                }
            }

            pub fn encode_blocks(
                src: &[f32],
                d: &mut [u8],
                s: &mut [F8E8M0FNU],
                rnd: RoundingMode,
            ) -> Result<(), MicroscalingError> {
                if src.len() % Self::BLOCK_ELEMS != 0 {
                    return Err(MicroscalingError::UnalignedElementCount {
                        align_elems: Self::BLOCK_ELEMS,
                        actual: src.len(),
                    });
                }
                let n_blocks = src.len() / Self::BLOCK_ELEMS;
                let exp_d = n_blocks * Self::BLOCK_DATA_BYTES;
                if d.len() != exp_d {
                    return Err(MicroscalingError::DataBufferLenMismatch {
                        expected: exp_d,
                        actual: d.len(),
                    });
                }
                if s.len() != n_blocks {
                    return Err(MicroscalingError::ScaleBufferLenMismatch {
                        expected: n_blocks,
                        actual: s.len(),
                    });
                }
                for b in 0..n_blocks {
                    let src_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32");
                    let dst_arr: &mut [u8; 32] =
                        (&mut d[b * 32..(b + 1) * 32]).try_into().expect("32B");
                    s[b] = Self::encode_block(src_arr, dst_arr, rnd, b as u64);
                }
                Ok(())
            }

            pub fn decode_blocks(
                view: MicroscalingBlockView<'_>,
                dst: &mut [f32],
            ) -> Result<(), MicroscalingError> {
                if view.scheme != Self::SCHEME {
                    return Err(MicroscalingError::UnsupportedScheme(view.scheme));
                }
                let expected_elems = view.num_elements();
                if dst.len() != expected_elems {
                    return Err(MicroscalingError::DataBufferLenMismatch {
                        expected: expected_elems,
                        actual: dst.len(),
                    });
                }
                for b in 0..view.num_blocks {
                    let blk: &[u8; 32] = view.block_data(b)?.try_into().expect("32B");
                    let scale = view.e8m0_scale(b)?;
                    let out: &mut [f32; 32] =
                        (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
                    Self::decode_block(blk, scale, out);
                }
                Ok(())
            }

            #[inline]
            pub fn dot_f32_block(src: &[u8; 32], s: F8E8M0FNU, rhs: &[f32; 32]) -> f32 {
                if s.is_nan() {
                    return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
                }
                let mut a0 = 0.0f32;
                let mut a1 = 0.0f32;
                let mut a2 = 0.0f32;
                let mut a3 = 0.0f32;
                for g in 0..8 {
                    let base = g * 4;
                    a0 += $lut[src[base] as usize] * rhs[base];
                    a1 += $lut[src[base + 1] as usize] * rhs[base + 1];
                    a2 += $lut[src[base + 2] as usize] * rhs[base + 2];
                    a3 += $lut[src[base + 3] as usize] * rhs[base + 3];
                }
                ((a0 + a1) + (a2 + a3)) * s.to_f32_pow2()
            }
        }
    };
}

impl_mxfp8_codec!(
    Mxfp8E4M3Codec,
    QuantScheme::Mxfp8E4M3,
    FloatSpec::F8_E4M3FN,
    FP8_E4M3FN_LUT,
    8,
    448.0,
    false
);
impl_mxfp8_codec!(
    Mxfp8E5M2Codec,
    QuantScheme::Mxfp8E5M2,
    FloatSpec::F8_E5M2,
    FP8_E5M2_LUT,
    15,
    57344.0,
    true
);

// ============================================================================
// 8. MicroscalingBlockView<'a> (Zero-copy split-buffer view, <= 7 * usize)
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MicroscalingBlockView<'a> {
    pub scheme: QuantScheme,
    pub data: &'a [u8],
    pub primary_scales: &'a [u8],
    pub secondary_scale: Option<f32>,
    pub num_blocks: usize,
}

impl<'a> MicroscalingBlockView<'a> {
    pub fn new_mx(
        scheme: QuantScheme,
        data: &'a [u8],
        scales: &'a [u8],
    ) -> Result<Self, MicroscalingError> {
        let block_bytes = match scheme {
            QuantScheme::Mxfp4E2M1 => 16,
            QuantScheme::Mxfp6E2M3 | QuantScheme::Mxfp6E3M2 => 24,
            QuantScheme::Mxfp8E4M3 | QuantScheme::Mxfp8E5M2 => 32,
            other => return Err(MicroscalingError::UnsupportedScheme(other)),
        };
        let num_blocks = scales.len();
        let expected_data = num_blocks
            .checked_mul(block_bytes)
            .ok_or(MicroscalingError::ByteSizeOverflow { numel: num_blocks })?;
        if data.len() != expected_data {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: expected_data,
                actual: data.len(),
            });
        }
        Ok(Self {
            scheme,
            data,
            primary_scales: scales,
            secondary_scale: None,
            num_blocks,
        })
    }

    pub fn new_nvfp4(
        data: &'a [u8],
        scales: &'a [u8],
        s_global: f32,
    ) -> Result<Self, MicroscalingError> {
        if !s_global.is_finite() || s_global <= 0.0 {
            return Err(MicroscalingError::InvalidTensorScale {
                scale_bits: s_global.to_bits(),
            });
        }
        let num_blocks = scales.len();
        let expected_data = num_blocks
            .checked_mul(8)
            .ok_or(MicroscalingError::ByteSizeOverflow { numel: num_blocks })?;
        if data.len() != expected_data {
            return Err(MicroscalingError::DataBufferLenMismatch {
                expected: expected_data,
                actual: data.len(),
            });
        }
        Ok(Self {
            scheme: QuantScheme::Nvfp4E2M1,
            data,
            primary_scales: scales,
            secondary_scale: Some(s_global),
            num_blocks,
        })
    }

    pub const fn num_elements(&self) -> usize {
        let blk_elems = self.scheme.block_spec().block_elements as usize;
        self.num_blocks * blk_elems
    }

    pub fn block_data(&self, block_idx: usize) -> Result<&'a [u8], MicroscalingError> {
        if block_idx >= self.num_blocks {
            return Err(MicroscalingError::BlockIndexOutOfBounds {
                index: block_idx,
                num_blocks: self.num_blocks,
            });
        }
        let blk_bytes = self.scheme.block_spec().data_block_bytes as usize;
        let off = block_idx * blk_bytes;
        Ok(&self.data[off..off + blk_bytes])
    }

    pub fn e8m0_scale(&self, block_idx: usize) -> Result<F8E8M0FNU, MicroscalingError> {
        if block_idx >= self.num_blocks {
            return Err(MicroscalingError::BlockIndexOutOfBounds {
                index: block_idx,
                num_blocks: self.num_blocks,
            });
        }
        Ok(F8E8M0FNU::from_bits(self.primary_scales[block_idx]))
    }

    pub fn e4m3_scale(&self, block_idx: usize) -> Result<F8E4M3FN, MicroscalingError> {
        if block_idx >= self.num_blocks {
            return Err(MicroscalingError::BlockIndexOutOfBounds {
                index: block_idx,
                num_blocks: self.num_blocks,
            });
        }
        Ok(F8E4M3FN::from_bits(self.primary_scales[block_idx]))
    }

    pub fn slice_blocks(&self, start: usize, count: usize) -> Result<Self, MicroscalingError> {
        let end = start
            .checked_add(count)
            .ok_or(MicroscalingError::BlockIndexOutOfBounds {
                index: start,
                num_blocks: self.num_blocks,
            })?;
        if end > self.num_blocks {
            return Err(MicroscalingError::BlockIndexOutOfBounds {
                index: end,
                num_blocks: self.num_blocks,
            });
        }
        let blk_bytes = self.scheme.block_spec().data_block_bytes as usize;
        Ok(Self {
            scheme: self.scheme,
            data: &self.data[start * blk_bytes..end * blk_bytes],
            primary_scales: &self.primary_scales[start..end],
            secondary_scale: self.secondary_scale,
            num_blocks: count,
        })
    }
}

// ============================================================================
// QuantCodecPair implementations for all 7 codecs in 008
// ============================================================================

macro_rules! impl_mx_quant_codec_pair {
    ($ty:ty, $blk_bytes:expr) => {
        impl QuantCodecPair for $ty {
            fn storage_format(&self) -> StorageFormat {
                StorageFormat::BlockQuantized(<$ty>::SCHEME)
            }
            fn block_elements(&self) -> usize {
                <$ty>::BLOCK_ELEMS
            }
            fn block_bytes(&self) -> usize {
                <$ty>::BLOCK_DATA_BYTES
            }
            fn scale_storage_mode(&self) -> ScaleStorageMode {
                ScaleStorageMode::SplitScaleBuffer
            }
            fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
                if numel % <$ty>::BLOCK_ELEMS != 0 {
                    return Err(QuantCodecError::UnalignedElementCount {
                        scheme: Some(<$ty>::SCHEME),
                        block_elems: <$ty>::BLOCK_ELEMS,
                        actual: numel,
                    });
                }
                let blocks = numel / <$ty>::BLOCK_ELEMS;
                blocks
                    .checked_mul(<$ty>::BLOCK_DATA_BYTES)
                    .ok_or(QuantCodecError::ByteSizeOverflow {
                        numel: numel as u64,
                    })
            }
            fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
                if numel % <$ty>::BLOCK_ELEMS != 0 {
                    return Err(QuantCodecError::UnalignedElementCount {
                        scheme: Some(<$ty>::SCHEME),
                        block_elems: <$ty>::BLOCK_ELEMS,
                        actual: numel,
                    });
                }
                Ok(numel / <$ty>::BLOCK_ELEMS)
            }
            fn encode_from_f32(
                &self,
                src: &[f32],
                dst: &mut [u8],
                s_out: &mut [f32],
                rnd: RoundingMode,
            ) -> Result<(), QuantCodecError> {
                let req_d = self.required_dst_bytes(src.len())?;
                let req_s = self.required_scale_f32s(src.len())?;
                if dst.len() != req_d {
                    return Err(QuantCodecError::DataBufferLenMismatch {
                        expected: req_d,
                        actual: dst.len(),
                    });
                }
                if s_out.len() != req_s {
                    return Err(QuantCodecError::ScaleBufferLenMismatch {
                        expected: req_s,
                        actual: s_out.len(),
                    });
                }
                for b in 0..req_s {
                    let s_arr: &[f32; 32] = src[b * 32..(b + 1) * 32].try_into().expect("32");
                    let d_arr: &mut [u8; $blk_bytes] = (&mut dst
                        [b * $blk_bytes..(b + 1) * $blk_bytes])
                        .try_into()
                        .expect("blk_bytes");
                    let e8m0 = <$ty>::encode_block(s_arr, d_arr, rnd, b as u64);
                    s_out[b] = e8m0.to_f32_pow2();
                }
                Ok(())
            }
            fn decode_to_f32(
                &self,
                src: &[u8],
                scale: &[f32],
                dst: &mut [f32],
            ) -> Result<(), QuantCodecError> {
                let req_d = self.required_dst_bytes(dst.len())?;
                let req_s = self.required_scale_f32s(dst.len())?;
                if src.len() != req_d {
                    return Err(QuantCodecError::DataBufferLenMismatch {
                        expected: req_d,
                        actual: src.len(),
                    });
                }
                if scale.len() != req_s {
                    return Err(QuantCodecError::ScaleBufferLenMismatch {
                        expected: req_s,
                        actual: scale.len(),
                    });
                }
                for b in 0..req_s {
                    let d_arr: &[u8; $blk_bytes] = src[b * $blk_bytes..(b + 1) * $blk_bytes]
                        .try_into()
                        .expect("blk_bytes");
                    let e8m0 = F8E8M0FNU::from_f32_ceil_pow2(scale[b]);
                    let out: &mut [f32; 32] =
                        (&mut dst[b * 32..(b + 1) * 32]).try_into().expect("32");
                    <$ty>::decode_block(d_arr, e8m0, out);
                }
                Ok(())
            }
            fn dot_f32(
                &self,
                q_lhs: &[u8],
                lhs_scale: &[f32],
                rhs_f32: &[f32],
            ) -> Result<f32, QuantCodecError> {
                let req_d = self.required_dst_bytes(rhs_f32.len())?;
                let req_s = self.required_scale_f32s(rhs_f32.len())?;
                if q_lhs.len() != req_d {
                    return Err(QuantCodecError::DataBufferLenMismatch {
                        expected: req_d,
                        actual: q_lhs.len(),
                    });
                }
                if lhs_scale.len() != req_s {
                    return Err(QuantCodecError::ScaleBufferLenMismatch {
                        expected: req_s,
                        actual: lhs_scale.len(),
                    });
                }
                let mut acc = 0.0f32;
                for b in 0..req_s {
                    let d_arr: &[u8; $blk_bytes] = q_lhs[b * $blk_bytes..(b + 1) * $blk_bytes]
                        .try_into()
                        .expect("blk_bytes");
                    let e8m0 = F8E8M0FNU::from_f32_ceil_pow2(lhs_scale[b]);
                    let r_arr: &[f32; 32] = rhs_f32[b * 32..(b + 1) * 32].try_into().expect("32");
                    acc += <$ty>::dot_f32_block(d_arr, e8m0, r_arr);
                }
                Ok(acc)
            }
        }
    };
}

impl_mx_quant_codec_pair!(Mxfp4Codec, 16);
impl_mx_quant_codec_pair!(Mxfp6E2M3Codec, 24);
impl_mx_quant_codec_pair!(Mxfp6E3M2Codec, 24);
impl_mx_quant_codec_pair!(Mxfp8E4M3Codec, 32);
impl_mx_quant_codec_pair!(Mxfp8E5M2Codec, 32);

impl QuantCodecPair for Nvfp4TwoLevelCodec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::BlockQuantized(Self::SCHEME)
    }
    fn block_elements(&self) -> usize {
        Self::BLOCK_ELEMS
    }
    fn block_bytes(&self) -> usize {
        Self::BLOCK_DATA_BYTES
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::SplitTwoLevel
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        if numel % Self::BLOCK_ELEMS != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(Self::SCHEME),
                block_elems: Self::BLOCK_ELEMS,
                actual: numel,
            });
        }
        (numel / Self::BLOCK_ELEMS)
            .checked_mul(Self::BLOCK_DATA_BYTES)
            .ok_or(QuantCodecError::ByteSizeOverflow {
                numel: numel as u64,
            })
    }
    fn required_scale_f32s(&self, numel: usize) -> Result<usize, QuantCodecError> {
        if numel % Self::BLOCK_ELEMS != 0 {
            return Err(QuantCodecError::UnalignedElementCount {
                scheme: Some(Self::SCHEME),
                block_elems: Self::BLOCK_ELEMS,
                actual: numel,
            });
        }
        // `n_blocks` local E4M3FN scales (decoded to f32) + 1 trailing global `s_g`.
        Ok(numel / Self::BLOCK_ELEMS + 1)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(src.len())?;
        let req_s = self.required_scale_f32s(src.len())?;
        if dst.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: dst.len(),
            });
        }
        if s_out.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: s_out.len(),
            });
        }
        let n_blocks = src.len() / Self::BLOCK_ELEMS;
        let s_g = Self::compute_tensor_scale(src).map_err(QuantCodecError::Microscaling)?;
        for b in 0..n_blocks {
            let chunk = &src[b * 16..(b + 1) * 16];
            let mut blk_amax = 0.0f32;
            for &v in chunk {
                let av = f32_abs(v);
                if av > blk_amax {
                    blk_amax = av;
                }
            }
            let s_blk =
                F8E4M3FN::encode_f32(blk_amax / (Self::FP4_MAX * s_g), RoundingMode::NearestEven, 0);
            s_out[b] = s_blk.to_f32();
            let s_eff = s_blk.to_f32() * s_g;
            let inv_eff = if s_eff == 0.0 { 0.0 } else { 1.0 / s_eff };
            for i in 0..8 {
                let q0 = encode_validated(
                    chunk[i * 2] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2) as u64,
                );
                let q1 = encode_validated(
                    chunk[i * 2 + 1] * inv_eff,
                    Self::ELEM_SPEC,
                    rnd,
                    (b as u64) * 16 + (i * 2 + 1) as u64,
                );
                dst[b * 8 + i] = (q0 & 0x0F) | ((q1 & 0x0F) << 4);
            }
        }
        s_out[n_blocks] = s_g;
        Ok(())
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let req_d = self.required_dst_bytes(dst.len())?;
        let req_s = self.required_scale_f32s(dst.len())?;
        if src.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: src.len(),
            });
        }
        if scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: scale.len(),
            });
        }
        let n_blocks = dst.len() / Self::BLOCK_ELEMS;
        let s_g = scale[n_blocks];
        for b in 0..n_blocks {
            let blk: &[u8; 8] = src[b * 8..(b + 1) * 8].try_into().expect("8B");
            let s_blk = F8E4M3FN::encode_f32(scale[b], RoundingMode::NearestEven, 0);
            let out: &mut [f32; 16] = (&mut dst[b * 16..(b + 1) * 16]).try_into().expect("16");
            Self::decode_block(blk, s_blk, s_g, out);
        }
        Ok(())
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let req_d = self.required_dst_bytes(rhs_f32.len())?;
        let req_s = self.required_scale_f32s(rhs_f32.len())?;
        if q_lhs.len() != req_d {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req_d,
                actual: q_lhs.len(),
            });
        }
        if lhs_scale.len() != req_s {
            return Err(QuantCodecError::ScaleBufferLenMismatch {
                expected: req_s,
                actual: lhs_scale.len(),
            });
        }
        let n_blocks = rhs_f32.len() / Self::BLOCK_ELEMS;
        let s_g = lhs_scale[n_blocks];
        let mut acc = 0.0f32;
        for b in 0..n_blocks {
            let blk: &[u8; 8] = q_lhs[b * 8..(b + 1) * 8].try_into().expect("8B");
            let s_blk = F8E4M3FN::encode_f32(lhs_scale[b], RoundingMode::NearestEven, 0);
            let r_arr: &[f32; 16] = rhs_f32[b * 16..(b + 1) * 16].try_into().expect("16");
            acc += Self::dot_f32_block(blk, s_blk, s_g, r_arr);
        }
        Ok(acc)
    }
}

impl QuantCodecPair for PackedSubByteCodec {
    fn storage_format(&self) -> StorageFormat {
        StorageFormat::PackedSubByte(self.spec)
    }
    fn block_elements(&self) -> usize {
        self.group_elements()
    }
    fn block_bytes(&self) -> usize {
        self.group_bytes()
    }
    fn scale_storage_mode(&self) -> ScaleStorageMode {
        ScaleStorageMode::Unscaled
    }
    fn required_dst_bytes(&self, numel: usize) -> Result<usize, QuantCodecError> {
        self.checked_packed_bytes(numel)
            .map_err(QuantCodecError::Microscaling)
    }
    fn required_scale_f32s(&self, _numel: usize) -> Result<usize, QuantCodecError> {
        Ok(0)
    }
    fn encode_from_f32(
        &self,
        src: &[f32],
        dst: &mut [u8],
        _s_out: &mut [f32],
        rnd: RoundingMode,
    ) -> Result<(), QuantCodecError> {
        self.encode_slice(src, dst, rnd)
            .map_err(QuantCodecError::Microscaling)
    }
    fn decode_to_f32(
        &self,
        src: &[u8],
        _scale: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        self.decode_slice(src, dst)
            .map_err(QuantCodecError::Microscaling)
    }
    fn dot_f32(
        &self,
        q_lhs: &[u8],
        _lhs_scale: &[f32],
        rhs_f32: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let req = self.required_dst_bytes(rhs_f32.len())?;
        if q_lhs.len() != req {
            return Err(QuantCodecError::DataBufferLenMismatch {
                expected: req,
                actual: q_lhs.len(),
            });
        }
        let fspec = self.float_spec();
        let mut acc = 0.0f32;
        for (i, &r) in rhs_f32.iter().enumerate() {
            let raw = self
                .read_raw_bits_at(q_lhs, i)
                .map_err(QuantCodecError::Microscaling)?;
            acc += decode_validated(raw, fspec) * r;
        }
        Ok(acc)
    }
}

// ============================================================================
// 9. MicroscalingError
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MicroscalingError {
    UnsupportedScheme(QuantScheme),
    NotSubByteSpec { total_bits: u8 },
    InvalidFloatSpec(SoftFloatError),
    UnalignedElementCount { align_elems: usize, actual: usize },
    DataBufferLenMismatch { expected: usize, actual: usize },
    ScaleBufferLenMismatch { expected: usize, actual: usize },
    MissingSecondaryScale { scheme: QuantScheme },
    UnexpectedSecondaryScale { scheme: QuantScheme },
    InvalidTensorScale { scale_bits: u32 },
    BlockIndexOutOfBounds { index: usize, num_blocks: usize },
    ByteSizeOverflow { numel: usize },
}

impl fmt::Display for MicroscalingError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match *self {
            Self::UnsupportedScheme(s) => write!(f, "unsupported microscaling scheme {s:?}"),
            Self::NotSubByteSpec { total_bits } => {
                write!(f, "expected sub-byte FloatSpec (1..=7 bits), got {total_bits}")
            }
            Self::InvalidFloatSpec(e) => write!(f, "invalid FloatSpec: {e}"),
            Self::UnalignedElementCount {
                align_elems,
                actual,
            } => write!(
                f,
                "element count {actual} not aligned to {align_elems}"
            ),
            Self::DataBufferLenMismatch { expected, actual } => {
                write!(f, "data buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::ScaleBufferLenMismatch { expected, actual } => {
                write!(f, "scale buffer length mismatch: expected {expected}, got {actual}")
            }
            Self::MissingSecondaryScale { scheme } => {
                write!(f, "missing secondary global scale for {scheme:?}")
            }
            Self::UnexpectedSecondaryScale { scheme } => {
                write!(f, "unexpected secondary scale for {scheme:?}")
            }
            Self::InvalidTensorScale { scale_bits } => {
                write!(f, "invalid tensor scale bits 0x{scale_bits:08X}")
            }
            Self::BlockIndexOutOfBounds { index, num_blocks } => {
                write!(f, "block index {index} out of bounds for {num_blocks} blocks")
            }
            Self::ByteSizeOverflow { numel } => {
                write!(f, "byte size overflow for {numel} elements")
            }
        }
    }
}

impl core::error::Error for MicroscalingError {}

// Gate 0 layout proofs.
const _: () = {
    assert!(core::mem::size_of::<Mxfp4Codec>() == 0);
    assert!(core::mem::size_of::<Nvfp4TwoLevelCodec>() == 0);
    assert!(core::mem::size_of::<Mxfp6E2M3Codec>() == 0);
    assert!(core::mem::size_of::<Mxfp6E3M2Codec>() == 0);
    assert!(core::mem::size_of::<Mxfp8E4M3Codec>() == 0);
    assert!(core::mem::size_of::<Mxfp8E5M2Codec>() == 0);
    assert!(core::mem::size_of::<PackedSubByteCodec>() == 4);
    assert!(core::mem::align_of::<PackedSubByteCodec>() == 4);
    assert!(core::mem::size_of::<MicroscalingBlockView<'_>>() <= 7 * core::mem::size_of::<usize>());
};
