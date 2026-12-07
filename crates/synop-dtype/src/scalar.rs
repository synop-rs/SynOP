//! `003`: `ScalarCodec`, `ComplexScalar`, `F16`, `BF16`, `TF32`, `Complex64`, `Complex128`,
//! and `ScalarCastError` (`#![no_std]`, zero `libm`).

use core::cmp::Ordering;
use core::fmt;
use core::hash::Hash;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::format::ScalarDType;
use crate::softfloat::{FloatSpec, GenericSoftFloatEngine, RoundingMode};

/// Scalar conversion & canonical byte-codec trait for real and integer scalars only.
/// (`Complex64` / `Complex128` intentionally do NOT implement `ScalarCodec`.)
pub trait ScalarCodec: Copy + Sized + 'static {
    type Bits: Copy + Eq + Hash + 'static;

    const DTYPE: ScalarDType;
    const BYTE_SIZE: usize;
    const SPEC: Option<FloatSpec>;
    const ROUNDS_THROUGH_F32: bool;

    fn to_bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;
    fn to_f32(self) -> f32;
    fn to_f64(self) -> f64;
    fn from_f32(val: f32) -> Self;
    fn from_f32_rounded(val: f32, mode: RoundingMode, elem_idx: u64) -> Self;
    fn from_f64_rounded(val: f64, mode: RoundingMode, elem_idx: u64) -> Self;
    fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError>;
    fn is_nan(self) -> bool;
    fn is_infinite(self) -> bool;
    fn is_finite(self) -> bool;
    fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError>;
    fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError>;
}

/// Zero-`libm` complex scalar trait (uses `norm_sq()` and Smith's scaled division).
pub trait ComplexScalar: Copy + Sized + 'static {
    type Real: ScalarCodec;
    type Bits: Copy + Eq + Hash + 'static;

    const DTYPE: ScalarDType;
    const BYTE_SIZE: usize;

    fn new(re: Self::Real, im: Self::Real) -> Self;
    fn from_real(re: Self::Real) -> Self;
    fn re(self) -> Self::Real;
    fn im(self) -> Self::Real;
    fn conj(self) -> Self;
    fn neg(self) -> Self;
    fn norm_sq(self) -> Self::Real;
    fn add(self, rhs: Self) -> Self;
    fn sub(self, rhs: Self) -> Self;
    fn mul(self, rhs: Self) -> Self;
    fn div_smith(self, rhs: Self) -> Self;
    fn is_nan(self) -> bool;
    fn is_finite(self) -> bool;
    fn try_into_real(self) -> Result<Self::Real, ScalarCastError>;
    fn to_bits(self) -> Self::Bits;
    fn from_bits(bits: Self::Bits) -> Self;
}

/// Errors produced by checked scalar / complex conversions and byte-slice decoding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ScalarCastError {
    Overflow {
        src_dtype: ScalarDType,
        dst_dtype: ScalarDType,
    },
    UnderflowToZero {
        src_dtype: ScalarDType,
        dst_dtype: ScalarDType,
    },
    NanNotRepresentable {
        dst_dtype: ScalarDType,
    },
    InfinityNotRepresentable {
        dst_dtype: ScalarDType,
    },
    NegativeToUnsigned {
        dst_dtype: ScalarDType,
    },
    ComplexImaginaryNonZero {
        im_bits: u64,
    },
    NonCanonicalTf32Bits(u32),
    InvalidByteSliceLen {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for ScalarCastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Overflow { src_dtype, dst_dtype } => {
                write!(f, "overflow casting {src_dtype:?} -> {dst_dtype:?}")
            }
            Self::UnderflowToZero { src_dtype, dst_dtype } => {
                write!(f, "underflow to zero casting {src_dtype:?} -> {dst_dtype:?}")
            }
            Self::NanNotRepresentable { dst_dtype } => {
                write!(f, "NaN is not representable in {dst_dtype:?}")
            }
            Self::InfinityNotRepresentable { dst_dtype } => {
                write!(f, "Infinity is not representable in {dst_dtype:?}")
            }
            Self::NegativeToUnsigned { dst_dtype } => {
                write!(f, "negative value cannot cast to unsigned {dst_dtype:?}")
            }
            Self::ComplexImaginaryNonZero { im_bits } => {
                write!(f, "non-zero imaginary component (bits=0x{im_bits:016X})")
            }
            Self::NonCanonicalTf32Bits(raw) => {
                write!(f, "non-canonical TF32 low bits set: 0x{raw:08X}")
            }
            Self::InvalidByteSliceLen { expected, actual } => {
                write!(f, "invalid byte slice len: expected {expected}, got {actual}")
            }
        }
    }
}

impl core::error::Error for ScalarCastError {}

// ---------------------------------------------------------------------------
// F16 (IEEE 754 binary16, 2B, align 2)
// ---------------------------------------------------------------------------

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct F16(u16);

impl F16 {
    pub const ZERO: Self = Self(0x0000);
    pub const NEG_ZERO: Self = Self(0x8000);
    pub const ONE: Self = Self(0x3C00);
    pub const MAX: Self = Self(0x7BFF);
    pub const MIN: Self = Self(0xFBFF);
    pub const MIN_POSITIVE: Self = Self(0x0400);
    pub const MIN_SUBNORMAL: Self = Self(0x0001);
    pub const INFINITY: Self = Self(0x7C00);
    pub const NEG_INFINITY: Self = Self(0xFC00);
    pub const NAN: Self = Self(0x7E00);

    #[inline(always)]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Fast IEEE-754 binary32 -> binary16 RNE conversion (pure integer, 0 `libm`, bit-exact).
    #[inline(always)]
    pub const fn from_f32_const(val: f32) -> Self {
        let bits = val.to_bits();
        let sign16 = (bits >> 16) & 0x8000;
        let exp32 = ((bits >> 23) & 0xFF) as i32;
        let frac32 = bits & 0x007F_FFFF;

        if exp32 >= 113 && exp32 <= 142 {
            // Fast path: normal F16 range [-14..=15].
            let h_exp = ((exp32 - 112) as u32) << 10;
            let mant = frac32 >> 13;
            let rem = frac32 & 0x1FFF;
            let inc = if rem > 0x1000 || (rem == 0x1000 && (mant & 1) != 0) {
                1u32
            } else {
                0u32
            };
            return Self((sign16 | (h_exp + mant + inc)) as u16);
        }
        if exp32 == 255 {
            // Inf or NaN
            if frac32 != 0 {
                return Self(0x7E00);
            }
            return Self((sign16 | 0x7C00) as u16);
        }
        if exp32 > 142 {
            // Overflow -> +-Inf
            return Self((sign16 | 0x7C00) as u16);
        }
        // Underflow / F16 subnormal (exp32 < 113)
        if exp32 < 102 {
            return Self(sign16 as u16);
        }
        let sig = 0x0080_0000u32 | frac32;
        let shift = (126 - exp32) as u32; // in 14..=24
        let half = 1u32 << (shift - 1);
        let mask = (1u32 << shift) - 1;
        let mant = sig >> shift;
        let rem = sig & mask;
        let inc = if rem > half || (rem == half && (mant & 1) != 0) {
            1u32
        } else {
            0u32
        };
        Self((sign16 | (mant + inc)) as u16)
    }

    #[inline]
    pub const fn from_f32_rounded(val: f32, mode: RoundingMode, idx: u64) -> Self {
        if matches!(mode, RoundingMode::NearestEven) {
            return Self::from_f32_const(val);
        }
        Self(GenericSoftFloatEngine::encode_validated_f32_bits(
            FloatSpec::F16,
            val.to_bits(),
            mode,
            idx,
        ) as u16)
    }

    /// Fast IEEE-754 binary16 -> binary32 conversion (pure integer, 0 `libm`, bit-exact).
    #[inline(always)]
    pub const fn to_f32_const(self) -> f32 {
        let bits = self.0 as u32;
        let sign32 = (bits & 0x8000) << 16;
        let exp16 = (bits >> 10) & 0x1F;
        let mant16 = bits & 0x03FF;

        if exp16 != 0 && exp16 != 31 {
            // Normal F16 fast path: 4 integer ops, zero loops.
            return f32::from_bits(sign32 | ((exp16 + 112) << 23) | (mant16 << 13));
        }
        if exp16 == 0 {
            if mant16 == 0 {
                return f32::from_bits(sign32);
            }
            // Subnormal F16 -> normal F32 via leading_zeros (single lzcnt/bsr instruction).
            let lz = mant16.leading_zeros() - 21; // in 1..=10
            let exp32 = 113 - lz;
            let frac32 = (mant16 << (lz + 13)) & 0x007F_FFFF;
            return f32::from_bits(sign32 | (exp32 << 23) | frac32);
        }
        // exp16 == 31: Inf or canonical qNaN
        if mant16 == 0 {
            f32::from_bits(sign32 | 0x7F80_0000)
        } else {
            f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS)
        }
    }

    pub const fn abs(self) -> Self {
        Self(self.0 & 0x7FFF)
    }

    #[inline(always)]
    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7C00) == 0x7C00 && (self.0 & 0x03FF) != 0
    }

    pub const fn is_infinite(self) -> bool {
        (self.0 & 0x7FFF) == 0x7C00
    }

    pub const fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }

    pub const fn to_le_bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }

    pub const fn from_le_bytes(b: [u8; 2]) -> Self {
        Self(u16::from_le_bytes(b))
    }

    pub fn total_cmp(&self, other: &Self) -> Ordering {
        self.to_f32_const().total_cmp(&other.to_f32_const())
    }
}

impl Neg for F16 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x8000)
    }
}

impl ScalarCodec for F16 {
    type Bits = u16;
    const DTYPE: ScalarDType = ScalarDType::F16;
    const BYTE_SIZE: usize = 2;
    const SPEC: Option<FloatSpec> = Some(FloatSpec::F16);
    const ROUNDS_THROUGH_F32: bool = true;

    #[inline(always)]
    fn to_bits(self) -> u16 {
        self.0
    }
    #[inline(always)]
    fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self.to_f32_const()
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.to_f32_const() as f64
    }
    #[inline(always)]
    fn from_f32(val: f32) -> Self {
        Self::from_f32_const(val)
    }
    #[inline(always)]
    fn from_f32_rounded(val: f32, mode: RoundingMode, elem_idx: u64) -> Self {
        Self::from_f32_rounded(val, mode, elem_idx)
    }
    fn from_f64_rounded(val: f64, mode: RoundingMode, elem_idx: u64) -> Self {
        let f32_bits = GenericSoftFloatEngine::round_to_odd_f64_to_f32_bits(val.to_bits());
        Self(GenericSoftFloatEngine::encode_validated_f32_bits(
            FloatSpec::F16,
            f32_bits,
            mode,
            elem_idx,
        ) as u16)
    }
    fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError> {
        let encoded = Self::from_f64_rounded(val, RoundingMode::NearestEven, 0);
        if val.is_finite() && encoded.is_infinite() {
            return Err(ScalarCastError::Overflow {
                src_dtype: ScalarDType::F64,
                dst_dtype: ScalarDType::F16,
            });
        }
        Ok(encoded)
    }
    fn is_nan(self) -> bool {
        F16::is_nan(self)
    }
    fn is_infinite(self) -> bool {
        F16::is_infinite(self)
    }
    fn is_finite(self) -> bool {
        !self.is_nan() && !self.is_infinite()
    }
    fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError> {
        if dst.len() != 2 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 2,
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError> {
        if src.len() != 2 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 2,
                actual: src.len(),
            });
        }
        Ok(Self::from_le_bytes([src[0], src[1]]))
    }
}

// ---------------------------------------------------------------------------
// BF16 (Brain Float 16, 2B, align 2)
// ---------------------------------------------------------------------------

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct BF16(u16);

impl BF16 {
    pub const ZERO: Self = Self(0x0000);
    pub const NEG_ZERO: Self = Self(0x8000);
    pub const ONE: Self = Self(0x3F80);
    pub const MAX: Self = Self(0x7F7F);
    pub const MIN: Self = Self(0xFF7F);
    pub const MIN_POSITIVE: Self = Self(0x0080);
    pub const MIN_SUBNORMAL: Self = Self(0x0001);
    pub const INFINITY: Self = Self(0x7F80);
    pub const NEG_INFINITY: Self = Self(0xFF80);
    pub const NAN: Self = Self(0x7FC0);

    #[inline(always)]
    pub const fn from_bits(bits: u16) -> Self {
        Self(bits)
    }

    #[inline(always)]
    pub const fn to_bits(self) -> u16 {
        self.0
    }

    /// Fast IEEE-754 binary32 -> BF16 RNE conversion (branchless, auto-vectorizes to AVX2).
    #[inline(always)]
    pub const fn from_f32_const(val: f32) -> Self {
        let bits = val.to_bits();
        let rounding_bias = 0x0000_7FFFu32.wrapping_add((bits >> 16) & 1);
        let rounded = (bits.wrapping_add(rounding_bias) >> 16) as u16;
        let is_nan = (bits & 0x7FFF_FFFF) > 0x7F80_0000;
        Self(if is_nan { 0x7FC0 } else { rounded })
    }

    #[inline]
    pub const fn from_f32_rounded(val: f32, mode: RoundingMode, idx: u64) -> Self {
        if matches!(mode, RoundingMode::NearestEven) {
            return Self::from_f32_const(val);
        }
        Self(GenericSoftFloatEngine::encode_validated_f32_bits(
            FloatSpec::BF16,
            val.to_bits(),
            mode,
            idx,
        ) as u16)
    }

    #[inline(always)]
    pub const fn to_f32_const(self) -> f32 {
        let raw = if self.is_nan() {
            GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS
        } else {
            (self.0 as u32) << 16
        };
        f32::from_bits(raw)
    }

    pub const fn abs(self) -> Self {
        Self(self.0 & 0x7FFF)
    }

    #[inline(always)]
    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7F80) == 0x7F80 && (self.0 & 0x007F) != 0
    }

    pub const fn is_infinite(self) -> bool {
        (self.0 & 0x7FFF) == 0x7F80
    }

    pub const fn is_sign_negative(self) -> bool {
        (self.0 & 0x8000) != 0
    }

    pub const fn to_le_bytes(self) -> [u8; 2] {
        self.0.to_le_bytes()
    }

    pub const fn from_le_bytes(b: [u8; 2]) -> Self {
        Self(u16::from_le_bytes(b))
    }

    pub fn total_cmp(&self, other: &Self) -> Ordering {
        self.to_f32_const().total_cmp(&other.to_f32_const())
    }
}

impl Neg for BF16 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x8000)
    }
}

impl ScalarCodec for BF16 {
    type Bits = u16;
    const DTYPE: ScalarDType = ScalarDType::BF16;
    const BYTE_SIZE: usize = 2;
    const SPEC: Option<FloatSpec> = Some(FloatSpec::BF16);
    const ROUNDS_THROUGH_F32: bool = true;

    #[inline(always)]
    fn to_bits(self) -> u16 {
        self.0
    }
    #[inline(always)]
    fn from_bits(bits: u16) -> Self {
        Self(bits)
    }
    #[inline(always)]
    fn to_f32(self) -> f32 {
        self.to_f32_const()
    }
    #[inline(always)]
    fn to_f64(self) -> f64 {
        self.to_f32_const() as f64
    }
    #[inline(always)]
    fn from_f32(val: f32) -> Self {
        Self::from_f32_const(val)
    }
    #[inline(always)]
    fn from_f32_rounded(val: f32, mode: RoundingMode, elem_idx: u64) -> Self {
        Self::from_f32_rounded(val, mode, elem_idx)
    }
    fn from_f64_rounded(val: f64, mode: RoundingMode, elem_idx: u64) -> Self {
        let f32_bits = GenericSoftFloatEngine::round_to_odd_f64_to_f32_bits(val.to_bits());
        Self(GenericSoftFloatEngine::encode_validated_f32_bits(
            FloatSpec::BF16,
            f32_bits,
            mode,
            elem_idx,
        ) as u16)
    }
    fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError> {
        let encoded = Self::from_f64_rounded(val, RoundingMode::NearestEven, 0);
        if val.is_finite() && encoded.is_infinite() {
            return Err(ScalarCastError::Overflow {
                src_dtype: ScalarDType::F64,
                dst_dtype: ScalarDType::BF16,
            });
        }
        Ok(encoded)
    }
    fn is_nan(self) -> bool {
        BF16::is_nan(self)
    }
    fn is_infinite(self) -> bool {
        BF16::is_infinite(self)
    }
    fn is_finite(self) -> bool {
        !self.is_nan() && !self.is_infinite()
    }
    fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError> {
        if dst.len() != 2 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 2,
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError> {
        if src.len() != 2 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 2,
                actual: src.len(),
            });
        }
        Ok(Self::from_le_bytes([src[0], src[1]]))
    }
}

// ---------------------------------------------------------------------------
// TF32 (19-bit TensorFloat-32 stored in upper 19 bits of u32; bits [12:0] == 0)
// ---------------------------------------------------------------------------

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct TF32(u32);

impl TF32 {
    pub const LOW_MASK: u32 = 0x0000_1FFF;
    pub const CANONICAL_MASK: u32 = 0xFFFF_E000;
    pub const ZERO: Self = Self(0x0000_0000);
    pub const ONE: Self = Self(0x3F80_0000);
    pub const MAX: Self = Self(0x7F7F_E000);
    pub const INFINITY: Self = Self(0x7F80_0000);
    pub const NEG_INFINITY: Self = Self(0xFF80_0000);
    pub const NAN: Self = Self(0x7FC0_0000);

    pub const fn try_from_bits(raw: u32) -> Result<Self, ScalarCastError> {
        if (raw & Self::LOW_MASK) != 0 {
            return Err(ScalarCastError::NonCanonicalTf32Bits(raw));
        }
        Ok(Self(raw))
    }

    pub const fn from_bits_canonicalized(raw: u32) -> Self {
        Self(raw & Self::CANONICAL_MASK)
    }

    pub const fn to_bits(self) -> u32 {
        self.0
    }

    /// Fast IEEE-754 binary32 -> TF32 RNE conversion (branchless, bits `[12:0] == 0`).
    #[inline(always)]
    pub const fn from_f32_const(val: f32) -> Self {
        let bits = val.to_bits();
        let rounding_bias = 0x0000_0FFFu32.wrapping_add((bits >> 13) & 1);
        let rounded = bits.wrapping_add(rounding_bias) & Self::CANONICAL_MASK;
        let is_nan = (bits & 0x7FFF_FFFF) > 0x7F80_0000;
        Self(if is_nan { 0x7FC0_0000 } else { rounded })
    }

    pub const fn from_f32_rounded(val: f32, mode: RoundingMode, idx: u64) -> Self {
        let packed19 = GenericSoftFloatEngine::encode_validated_f32_bits(
            FloatSpec::TF32,
            val.to_bits(),
            mode,
            idx,
        );
        Self(packed19 << 13)
    }

    pub const fn to_f32_const(self) -> f32 {
        if self.is_nan() {
            return f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS);
        }
        f32::from_bits(self.0)
    }

    pub const fn abs(self) -> Self {
        Self(self.0 & 0x7FFF_E000)
    }

    pub const fn is_nan(self) -> bool {
        (self.0 & 0x7F80_0000) == 0x7F80_0000 && (self.0 & 0x007F_E000) != 0
    }

    pub const fn is_infinite(self) -> bool {
        (self.0 & 0x7FFF_E000) == 0x7F80_0000
    }

    pub const fn to_le_bytes(self) -> [u8; 4] {
        self.0.to_le_bytes()
    }

    pub const fn from_le_bytes_canonicalized(b: [u8; 4]) -> Self {
        Self::from_bits_canonicalized(u32::from_le_bytes(b))
    }

    pub fn total_cmp(&self, other: &Self) -> Ordering {
        self.to_f32_const().total_cmp(&other.to_f32_const())
    }
}

impl Neg for TF32 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x8000_0000)
    }
}

impl ScalarCodec for TF32 {
    type Bits = u32;
    const DTYPE: ScalarDType = ScalarDType::TF32;
    const BYTE_SIZE: usize = 4;
    const SPEC: Option<FloatSpec> = Some(FloatSpec::TF32);
    const ROUNDS_THROUGH_F32: bool = true;

    fn to_bits(self) -> u32 {
        self.0
    }
    fn from_bits(bits: u32) -> Self {
        Self::from_bits_canonicalized(bits)
    }
    fn to_f32(self) -> f32 {
        self.to_f32_const()
    }
    fn to_f64(self) -> f64 {
        self.to_f32_const() as f64
    }
    fn from_f32(val: f32) -> Self {
        Self::from_f32_const(val)
    }
    fn from_f32_rounded(val: f32, mode: RoundingMode, elem_idx: u64) -> Self {
        Self::from_f32_rounded(val, mode, elem_idx)
    }
    fn from_f64_rounded(val: f64, mode: RoundingMode, elem_idx: u64) -> Self {
        let f32_bits = GenericSoftFloatEngine::round_to_odd_f64_to_f32_bits(val.to_bits());
        let packed19 = GenericSoftFloatEngine::encode_validated_f32_bits(
            FloatSpec::TF32,
            f32_bits,
            mode,
            elem_idx,
        );
        Self(packed19 << 13)
    }
    fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError> {
        let encoded = Self::from_f64_rounded(val, RoundingMode::NearestEven, 0);
        if val.is_finite() && encoded.is_infinite() {
            return Err(ScalarCastError::Overflow {
                src_dtype: ScalarDType::F64,
                dst_dtype: ScalarDType::TF32,
            });
        }
        Ok(encoded)
    }
    fn is_nan(self) -> bool {
        TF32::is_nan(self)
    }
    fn is_infinite(self) -> bool {
        TF32::is_infinite(self)
    }
    fn is_finite(self) -> bool {
        !self.is_nan() && !self.is_infinite()
    }
    fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError> {
        if dst.len() != 4 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 4,
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError> {
        if src.len() != 4 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 4,
                actual: src.len(),
            });
        }
        Self::try_from_bits(u32::from_le_bytes([src[0], src[1], src[2], src[3]]))
    }
}

// ---------------------------------------------------------------------------
// ScalarCodec for native f32 & f64 (needed as ComplexScalar::Real)
// ---------------------------------------------------------------------------

impl ScalarCodec for f32 {
    type Bits = u32;
    const DTYPE: ScalarDType = ScalarDType::F32;
    const BYTE_SIZE: usize = 4;
    const SPEC: Option<FloatSpec> = Some(FloatSpec::F32);
    const ROUNDS_THROUGH_F32: bool = false;

    fn to_bits(self) -> u32 {
        f32::to_bits(self)
    }
    fn from_bits(bits: u32) -> Self {
        f32::from_bits(bits)
    }
    fn to_f32(self) -> f32 {
        self
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn from_f32(val: f32) -> Self {
        val
    }
    fn from_f32_rounded(val: f32, _mode: RoundingMode, _elem_idx: u64) -> Self {
        val
    }
    fn from_f64_rounded(val: f64, mode: RoundingMode, _elem_idx: u64) -> Self {
        match mode {
            RoundingMode::RoundToOdd => {
                f32::from_bits(GenericSoftFloatEngine::round_to_odd_f64_to_f32_bits(val.to_bits()))
            }
            _ => val as f32,
        }
    }
    fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError> {
        let out = val as f32;
        if val.is_finite() && out.is_infinite() {
            return Err(ScalarCastError::Overflow {
                src_dtype: ScalarDType::F64,
                dst_dtype: ScalarDType::F32,
            });
        }
        Ok(out)
    }
    fn is_nan(self) -> bool {
        f32::is_nan(self)
    }
    fn is_infinite(self) -> bool {
        f32::is_infinite(self)
    }
    fn is_finite(self) -> bool {
        f32::is_finite(self)
    }
    fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError> {
        if dst.len() != 4 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 4,
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError> {
        if src.len() != 4 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 4,
                actual: src.len(),
            });
        }
        Ok(f32::from_le_bytes([src[0], src[1], src[2], src[3]]))
    }
}

impl ScalarCodec for f64 {
    type Bits = u64;
    const DTYPE: ScalarDType = ScalarDType::F64;
    const BYTE_SIZE: usize = 8;
    const SPEC: Option<FloatSpec> = Some(FloatSpec::F64);
    const ROUNDS_THROUGH_F32: bool = false;

    fn to_bits(self) -> u64 {
        f64::to_bits(self)
    }
    fn from_bits(bits: u64) -> Self {
        f64::from_bits(bits)
    }
    fn to_f32(self) -> f32 {
        self as f32
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn from_f32(val: f32) -> Self {
        val as f64
    }
    fn from_f32_rounded(val: f32, _mode: RoundingMode, _elem_idx: u64) -> Self {
        val as f64
    }
    fn from_f64_rounded(val: f64, _mode: RoundingMode, _elem_idx: u64) -> Self {
        val
    }
    fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError> {
        Ok(val)
    }
    fn is_nan(self) -> bool {
        f64::is_nan(self)
    }
    fn is_infinite(self) -> bool {
        f64::is_infinite(self)
    }
    fn is_finite(self) -> bool {
        f64::is_finite(self)
    }
    fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError> {
        if dst.len() != 8 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 8,
                actual: dst.len(),
            });
        }
        dst.copy_from_slice(&self.to_le_bytes());
        Ok(())
    }
    fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError> {
        if src.len() != 8 {
            return Err(ScalarCastError::InvalidByteSliceLen {
                expected: 8,
                actual: src.len(),
            });
        }
        Ok(f64::from_le_bytes([
            src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7],
        ]))
    }
}

// ---------------------------------------------------------------------------
// Complex64 (8B, align 4) & Complex128 (16B, align 8) — Zero-Copy C99/NumPy ABI
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex64 {
    pub re: f32,
    pub im: f32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct Complex128 {
    pub re: f64,
    pub im: f64,
}

const _: () = {
    assert!(core::mem::size_of::<F16>() == 2 && core::mem::align_of::<F16>() == 2);
    assert!(core::mem::size_of::<BF16>() == 2 && core::mem::align_of::<BF16>() == 2);
    assert!(core::mem::size_of::<TF32>() == 4 && core::mem::align_of::<TF32>() == 4);
    assert!(core::mem::size_of::<Complex64>() == 8 && core::mem::align_of::<Complex64>() == 4);
    assert!(core::mem::size_of::<Complex128>() == 16 && core::mem::align_of::<Complex128>() == 8);
};

impl Complex64 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    pub const fn to_c128(self) -> Complex128 {
        Complex128 {
            re: self.re as f64,
            im: self.im as f64,
        }
    }

    pub fn to_le_bytes(self) -> [u8; 8] {
        let r = self.re.to_le_bytes();
        let i = self.im.to_le_bytes();
        [r[0], r[1], r[2], r[3], i[0], i[1], i[2], i[3]]
    }

    pub fn from_le_bytes(b: [u8; 8]) -> Self {
        Self {
            re: f32::from_le_bytes([b[0], b[1], b[2], b[3]]),
            im: f32::from_le_bytes([b[4], b[5], b[6], b[7]]),
        }
    }
}

impl ComplexScalar for Complex64 {
    type Real = f32;
    type Bits = [u32; 2];
    const DTYPE: ScalarDType = ScalarDType::C64;
    const BYTE_SIZE: usize = 8;

    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }
    fn from_real(re: f32) -> Self {
        Self { re, im: 0.0 }
    }
    fn re(self) -> f32 {
        self.re
    }
    fn im(self) -> f32 {
        self.im
    }
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
    fn norm_sq(self) -> f32 {
        self.re * self.re + self.im * self.im
    }
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
    fn div_smith(self, rhs: Self) -> Self {
        if rhs.im.abs() <= rhs.re.abs() {
            let r = rhs.im / rhs.re;
            let d = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / d,
                im: (self.im - self.re * r) / d,
            }
        } else {
            let r = rhs.re / rhs.im;
            let d = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / d,
                im: (self.im * r - self.re) / d,
            }
        }
    }
    fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn try_into_real(self) -> Result<f32, ScalarCastError> {
        if self.im != 0.0 || self.im.is_nan() {
            return Err(ScalarCastError::ComplexImaginaryNonZero {
                im_bits: self.im.to_bits() as u64,
            });
        }
        Ok(self.re)
    }
    fn to_bits(self) -> [u32; 2] {
        [self.re.to_bits(), self.im.to_bits()]
    }
    fn from_bits(bits: [u32; 2]) -> Self {
        Self {
            re: f32::from_bits(bits[0]),
            im: f32::from_bits(bits[1]),
        }
    }
}

impl Add for Complex64 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        ComplexScalar::add(self, rhs)
    }
}
impl Sub for Complex64 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        ComplexScalar::sub(self, rhs)
    }
}
impl Mul for Complex64 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        ComplexScalar::mul(self, rhs)
    }
}
impl Div for Complex64 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        ComplexScalar::div_smith(self, rhs)
    }
}
impl Neg for Complex64 {
    type Output = Self;
    fn neg(self) -> Self {
        ComplexScalar::neg(self)
    }
}

impl Complex128 {
    pub const ZERO: Self = Self { re: 0.0, im: 0.0 };
    pub const ONE: Self = Self { re: 1.0, im: 0.0 };
    pub const I: Self = Self { re: 0.0, im: 1.0 };

    pub fn to_c64_rounded(self, mode: RoundingMode) -> Complex64 {
        Complex64 {
            re: f32::from_f64_rounded(self.re, mode, 0),
            im: f32::from_f64_rounded(self.im, mode, 1),
        }
    }

    pub fn to_le_bytes(self) -> [u8; 16] {
        let r = self.re.to_le_bytes();
        let i = self.im.to_le_bytes();
        [
            r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], i[0], i[1], i[2], i[3], i[4], i[5],
            i[6], i[7],
        ]
    }

    pub fn from_le_bytes(b: [u8; 16]) -> Self {
        Self {
            re: f64::from_le_bytes([b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7]]),
            im: f64::from_le_bytes([b[8], b[9], b[10], b[11], b[12], b[13], b[14], b[15]]),
        }
    }
}

impl ComplexScalar for Complex128 {
    type Real = f64;
    type Bits = [u64; 2];
    const DTYPE: ScalarDType = ScalarDType::C128;
    const BYTE_SIZE: usize = 16;

    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn from_real(re: f64) -> Self {
        Self { re, im: 0.0 }
    }
    fn re(self) -> f64 {
        self.re
    }
    fn im(self) -> f64 {
        self.im
    }
    fn conj(self) -> Self {
        Self {
            re: self.re,
            im: -self.im,
        }
    }
    fn neg(self) -> Self {
        Self {
            re: -self.re,
            im: -self.im,
        }
    }
    fn norm_sq(self) -> f64 {
        self.re * self.re + self.im * self.im
    }
    fn add(self, rhs: Self) -> Self {
        Self {
            re: self.re + rhs.re,
            im: self.im + rhs.im,
        }
    }
    fn sub(self, rhs: Self) -> Self {
        Self {
            re: self.re - rhs.re,
            im: self.im - rhs.im,
        }
    }
    fn mul(self, rhs: Self) -> Self {
        Self {
            re: self.re * rhs.re - self.im * rhs.im,
            im: self.re * rhs.im + self.im * rhs.re,
        }
    }
    fn div_smith(self, rhs: Self) -> Self {
        if rhs.im.abs() <= rhs.re.abs() {
            let r = rhs.im / rhs.re;
            let d = rhs.re + rhs.im * r;
            Self {
                re: (self.re + self.im * r) / d,
                im: (self.im - self.re * r) / d,
            }
        } else {
            let r = rhs.re / rhs.im;
            let d = rhs.im + rhs.re * r;
            Self {
                re: (self.re * r + self.im) / d,
                im: (self.im * r - self.re) / d,
            }
        }
    }
    fn is_nan(self) -> bool {
        self.re.is_nan() || self.im.is_nan()
    }
    fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }
    fn try_into_real(self) -> Result<f64, ScalarCastError> {
        if self.im != 0.0 || self.im.is_nan() {
            return Err(ScalarCastError::ComplexImaginaryNonZero {
                im_bits: self.im.to_bits(),
            });
        }
        Ok(self.re)
    }
    fn to_bits(self) -> [u64; 2] {
        [self.re.to_bits(), self.im.to_bits()]
    }
    fn from_bits(bits: [u64; 2]) -> Self {
        Self {
            re: f64::from_bits(bits[0]),
            im: f64::from_bits(bits[1]),
        }
    }
}

impl Add for Complex128 {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        ComplexScalar::add(self, rhs)
    }
}
impl Sub for Complex128 {
    type Output = Self;
    fn sub(self, rhs: Self) -> Self {
        ComplexScalar::sub(self, rhs)
    }
}
impl Mul for Complex128 {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        ComplexScalar::mul(self, rhs)
    }
}
impl Div for Complex128 {
    type Output = Self;
    fn div(self, rhs: Self) -> Self {
        ComplexScalar::div_smith(self, rhs)
    }
}
impl Neg for Complex128 {
    type Output = Self;
    fn neg(self) -> Self {
        ComplexScalar::neg(self)
    }
}
