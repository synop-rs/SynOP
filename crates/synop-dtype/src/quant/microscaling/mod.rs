//! Module `008`: 6 OCP MX / NVFP4 ZST codecs, `PackedSubByteCodec`, and `MicroscalingBlockView`.

use core::fmt;

use crate::fp8::{F8E4M3FN, F8E8M0FNU};
use crate::quant::spec::QuantScheme;
use crate::softfloat::{FloatSpec, GenericSoftFloatEngine, RoundingMode, SoftFloatError};

#[inline(always)]
pub(super) fn f32_abs(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

#[inline(always)]
pub(super) fn encode_validated(val: f32, spec: FloatSpec, rnd: RoundingMode, idx: u64) -> u8 {
    GenericSoftFloatEngine::encode_validated_f32_bits(spec, val.to_bits(), rnd, idx) as u8
}

#[inline(always)]
pub(super) fn decode_validated(raw: u8, spec: FloatSpec) -> f32 {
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
pub(super) const FP4_E2M1_LUT: [f32; 16] = build_lut_16(FloatSpec::FP4_E2M1FN);
pub(super) const FP6_E2M3_LUT: [f32; 64] = build_lut_64(FloatSpec::FP6_E2M3FN);
pub(super) const FP6_E3M2_LUT: [f32; 64] = build_lut_64(FloatSpec::FP6_E3M2FN);
pub(super) const FP8_E4M3FN_LUT: [f32; 256] = build_lut_256(FloatSpec::F8_E4M3FN);
pub(super) const FP8_E5M2_LUT: [f32; 256] = build_lut_256(FloatSpec::F8_E5M2);

#[inline]
pub(super) fn compute_mx_e8m0_scale(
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
        // Both preserve_inf and saturate-to-max map to F8E8M0FNU::MAX (0xFE = 2^127) since E8M0 has no Inf codepoint.
        let _ = preserve_inf;
        return F8E8M0FNU::MAX;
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

pub(super) const fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

mod mxfp;
mod nvfp4;
mod packed_sub_byte;

pub use mxfp::{Mxfp4Codec, Mxfp6E2M3Codec, Mxfp6E3M2Codec, Mxfp8E4M3Codec, Mxfp8E5M2Codec};
pub use nvfp4::Nvfp4TwoLevelCodec;
pub use packed_sub_byte::PackedSubByteCodec;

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
