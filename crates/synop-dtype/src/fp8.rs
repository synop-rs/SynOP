//! `004`: `Fp8Codec` trait, branchless 8-lane SWAR NaN checks, and all 9 FP8 1B wrappers.

use core::ops::Neg;

use crate::format::ScalarDType;
use crate::scalar::{ScalarCastError, ScalarCodec};
use crate::softfloat::{FloatSpec, GenericSoftFloatEngine, RoundingMode, SoftFloatError};

/// Shared 8-bit floating-point codec trait with branchless 8-lane SWAR NaN detection.
pub trait Fp8Codec: ScalarCodec<Bits = u8> {
    const FLOAT_SPEC: FloatSpec;
    const MAX_FINITE: Self;
    const MIN_POSITIVE_NORMAL: Self;
    const CANONICAL_NAN: Self;
    const POS_INF: Option<Self>;
    const HAS_NEGATIVE_ZERO: bool;
    const IS_SCALE_EXPONENT_ONLY: bool;

    fn encode_f32(val: f32, mode: RoundingMode, elem_idx: u64) -> Self {
        Self::from_bits(GenericSoftFloatEngine::encode_validated_f32_bits(
            Self::FLOAT_SPEC,
            val.to_bits(),
            mode,
            elem_idx,
        ) as u8)
    }

    fn decode_f32(self) -> f32 {
        f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(
            Self::FLOAT_SPEC,
            self.to_bits() as u32,
        ))
    }

    fn encode_slice(
        src: &[f32],
        dst: &mut [Self],
        mode: RoundingMode,
    ) -> Result<(), SoftFloatError> {
        if src.len() != dst.len() {
            return Err(SoftFloatError::SliceLengthMismatch {
                src_len: src.len(),
                dst_len: dst.len(),
            });
        }
        for (i, (&v, out)) in src.iter().zip(dst.iter_mut()).enumerate() {
            *out = Self::encode_f32(v, mode, i as u64);
        }
        Ok(())
    }

    fn decode_slice(src: &[Self], dst: &mut [f32]) -> Result<(), SoftFloatError> {
        if src.len() != dst.len() {
            return Err(SoftFloatError::SliceLengthMismatch {
                src_len: src.len(),
                dst_len: dst.len(),
            });
        }
        for (&raw, out) in src.iter().zip(dst.iter_mut()) {
            *out = raw.decode_f32();
        }
        Ok(())
    }

    /// Branchless 8-lane SWAR NaN detector over 8 packed FP8 bytes in a `u64`.
    fn swar_has_nan_u64(packed_8x: u64) -> bool;
}

/// Branchless SWAR helper: returns true iff any of the 8 bytes in `w` equals `target`.
#[inline]
const fn swar_has_byte_eq(w: u64, target: u8) -> bool {
    let x = w ^ u64::from_ne_bytes([target; 8]);
    let has_zero = x.wrapping_sub(0x0101_0101_0101_0101) & !x & 0x8080_8080_8080_8080;
    has_zero != 0
}

/// Branchless SWAR helper: returns true iff any byte `b` in `w` satisfies `(b & 0x7F) > threshold`.
/// Returns `false` safely for `threshold >= 0x7F` (since `(b & 0x7F) <= 0x7F` always holds),
/// preventing `u8` subtraction underflow / silent wrap-around.
#[inline]
const fn swar_has_abs_gt(w: u64, threshold: u8) -> bool {
    if threshold >= 0x7F {
        return false;
    }
    let mag = w & 0x7F7F_7F7F_7F7F_7F7F;
    let add = 0x7F - threshold;
    let bumped = mag.wrapping_add(u64::from_ne_bytes([add; 8]));
    (bumped & 0x8080_8080_8080_8080) != 0
}

const fn build_fp8_decode_lut(spec: FloatSpec) -> [f32; 256] {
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

macro_rules! impl_fp8_common {
    (
        $name:ident,
        $dtype:expr,
        $spec:expr,
        $max:expr,
        $min_norm:expr,
        $nan:expr,
        $pos_inf:expr,
        $has_neg_zero:expr,
        $scale_only:expr,
        $swar_expr:expr
    ) => {
        #[repr(transparent)]
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
        pub struct $name(u8);

        const _: () = {
            assert!(core::mem::size_of::<$name>() == 1);
            assert!(core::mem::align_of::<$name>() == 1);
        };

        impl $name {
            pub const MAX: Self = Self($max);
            pub const NAN: Self = Self($nan);
            /// Compile-time 256-entry L1-resident decode LUT (branchless, bit-exact with `GenericSoftFloatEngine`).
            pub const DECODE_LUT: [f32; 256] = build_fp8_decode_lut($spec);

            #[inline(always)]
            pub const fn from_bits(b: u8) -> Self {
                Self(b)
            }

            #[inline(always)]
            pub const fn to_bits(self) -> u8 {
                self.0
            }

            #[inline(always)]
            pub const fn to_f32_fast(self) -> f32 {
                Self::DECODE_LUT[self.0 as usize]
            }

            #[inline(always)]
            pub const fn swar_has_nan_u64(w: u64) -> bool {
                let f: fn(u64) -> bool = $swar_expr;
                let _ = f;
                $swar_expr(w)
            }
        }

        impl ScalarCodec for $name {
            type Bits = u8;
            const DTYPE: ScalarDType = $dtype;
            const BYTE_SIZE: usize = 1;
            const SPEC: Option<FloatSpec> = Some($spec);
            const ROUNDS_THROUGH_F32: bool = true;

            #[inline(always)]
            fn to_bits(self) -> u8 {
                self.0
            }
            #[inline(always)]
            fn from_bits(bits: u8) -> Self {
                Self(bits)
            }
            #[inline(always)]
            fn to_f32(self) -> f32 {
                Self::DECODE_LUT[self.0 as usize]
            }
            #[inline(always)]
            fn to_f64(self) -> f64 {
                Self::DECODE_LUT[self.0 as usize] as f64
            }
            #[inline]
            fn from_f32(val: f32) -> Self {
                <Self as Fp8Codec>::encode_f32(val, $spec.default_rounding(), 0)
            }
            #[inline]
            fn from_f32_rounded(val: f32, mode: RoundingMode, elem_idx: u64) -> Self {
                <Self as Fp8Codec>::encode_f32(val, mode, elem_idx)
            }
            fn from_f64_rounded(val: f64, mode: RoundingMode, elem_idx: u64) -> Self {
                let f32_bits =
                    GenericSoftFloatEngine::round_to_odd_f64_to_f32_bits(val.to_bits());
                Self(GenericSoftFloatEngine::encode_validated_f32_bits(
                    $spec, f32_bits, mode, elem_idx,
                ) as u8)
            }
            fn try_from_f64_checked(val: f64) -> Result<Self, ScalarCastError> {
                if val.is_infinite() && <Self as Fp8Codec>::POS_INF.is_none() {
                    return Err(ScalarCastError::InfinityNotRepresentable { dst_dtype: $dtype });
                }
                if !$spec.is_signed && val.is_sign_negative() && val != 0.0 {
                    return Err(ScalarCastError::NegativeToUnsigned { dst_dtype: $dtype });
                }
                Ok(Self::from_f64_rounded(val, $spec.default_rounding(), 0))
            }
            #[inline(always)]
            fn is_nan(self) -> bool {
                GenericSoftFloatEngine::is_nan_bits($spec, self.0 as u32)
            }
            #[inline(always)]
            fn is_infinite(self) -> bool {
                GenericSoftFloatEngine::is_inf_bits($spec, self.0 as u32)
            }
            #[inline(always)]
            fn is_finite(self) -> bool {
                !self.is_nan() && !self.is_infinite()
            }
            fn to_le_bytes_into(self, dst: &mut [u8]) -> Result<(), ScalarCastError> {
                if dst.len() != 1 {
                    return Err(ScalarCastError::InvalidByteSliceLen {
                        expected: 1,
                        actual: dst.len(),
                    });
                }
                dst[0] = self.0;
                Ok(())
            }
            fn from_le_bytes_slice(src: &[u8]) -> Result<Self, ScalarCastError> {
                if src.len() != 1 {
                    return Err(ScalarCastError::InvalidByteSliceLen {
                        expected: 1,
                        actual: src.len(),
                    });
                }
                Ok(Self(src[0]))
            }
        }

        impl Fp8Codec for $name {
            const FLOAT_SPEC: FloatSpec = $spec;
            const MAX_FINITE: Self = Self($max);
            const MIN_POSITIVE_NORMAL: Self = Self($min_norm);
            const CANONICAL_NAN: Self = Self($nan);
            const POS_INF: Option<Self> = $pos_inf;
            const HAS_NEGATIVE_ZERO: bool = $has_neg_zero;
            const IS_SCALE_EXPONENT_ONLY: bool = $scale_only;

            #[inline(always)]
            fn decode_f32(self) -> f32 {
                Self::DECODE_LUT[self.0 as usize]
            }

            #[inline(always)]
            fn swar_has_nan_u64(packed_8x: u64) -> bool {
                $name::swar_has_nan_u64(packed_8x)
            }
        }
    };
}

// --- Tier 1: Signed Standard / IEEE-like FP8 (impl Neg via self.0 ^ 0x80) ---

const fn swar_nan_e4m3fn(w: u64) -> bool {
    swar_has_byte_eq(w & 0x7F7F_7F7F_7F7F_7F7F, 0x7F)
}
const fn swar_nan_e5m2(w: u64) -> bool {
    swar_has_abs_gt(w, 0x7C)
}
const fn swar_nan_e3m4(w: u64) -> bool {
    swar_has_abs_gt(w, 0x70)
}
const fn swar_nan_e4m3(w: u64) -> bool {
    swar_has_abs_gt(w, 0x78)
}
const fn swar_nan_fnuz(w: u64) -> bool {
    swar_has_byte_eq(w, 0x80)
}
const fn swar_nan_ff_only(w: u64) -> bool {
    swar_has_byte_eq(w, 0xFF)
}

impl_fp8_common!(
    F8E4M3FN,
    ScalarDType::F8E4M3FN,
    FloatSpec::F8_E4M3FN,
    0x7E,
    0x08,
    0x7F,
    None,
    true,
    false,
    swar_nan_e4m3fn
);
impl_fp8_common!(
    F8E5M2,
    ScalarDType::F8E5M2,
    FloatSpec::F8_E5M2,
    0x7B,
    0x04,
    0x7E,
    Some(F8E5M2(0x7C)),
    true,
    false,
    swar_nan_e5m2
);
impl_fp8_common!(
    F8E3M4,
    ScalarDType::F8E3M4,
    FloatSpec::F8_E3M4,
    0x6F,
    0x10,
    0x78,
    Some(F8E3M4(0x70)),
    true,
    false,
    swar_nan_e3m4
);
impl_fp8_common!(
    F8E4M3,
    ScalarDType::F8E4M3,
    FloatSpec::F8_E4M3,
    0x77,
    0x08,
    0x7C,
    Some(F8E4M3(0x78)),
    true,
    false,
    swar_nan_e4m3
);

impl Neg for F8E4M3FN {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x80)
    }
}
impl Neg for F8E5M2 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x80)
    }
}
impl Neg for F8E3M4 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x80)
    }
}
impl Neg for F8E4M3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self(self.0 ^ 0x80)
    }
}

// --- Tier 2: Signed FNUZ FP8 (NO -0; Neg guards 0x00 and 0x80!) ---

impl_fp8_common!(
    F8E4M3FNUZ,
    ScalarDType::F8E4M3FNUZ,
    FloatSpec::F8_E4M3FNUZ,
    0x7F,
    0x08,
    0x80,
    None,
    false,
    false,
    swar_nan_fnuz
);
impl_fp8_common!(
    F8E5M2FNUZ,
    ScalarDType::F8E5M2FNUZ,
    FloatSpec::F8_E5M2FNUZ,
    0x7F,
    0x04,
    0x80,
    None,
    false,
    false,
    swar_nan_fnuz
);
impl_fp8_common!(
    F8E4M3B11FNUZ,
    ScalarDType::F8E4M3B11FNUZ,
    FloatSpec::F8_E4M3B11FNUZ,
    0x7F,
    0x08,
    0x80,
    None,
    false,
    false,
    swar_nan_fnuz
);

impl Neg for F8E4M3FNUZ {
    type Output = Self;
    fn neg(self) -> Self {
        if (self.0 & 0x7F) == 0 {
            self
        } else {
            Self(self.0 ^ 0x80)
        }
    }
}
impl Neg for F8E5M2FNUZ {
    type Output = Self;
    fn neg(self) -> Self {
        if (self.0 & 0x7F) == 0 {
            self
        } else {
            Self(self.0 ^ 0x80)
        }
    }
}
impl Neg for F8E4M3B11FNUZ {
    type Output = Self;
    fn neg(self) -> Self {
        if (self.0 & 0x7F) == 0 {
            self
        } else {
            Self(self.0 ^ 0x80)
        }
    }
}

// --- Tier 3: Unsigned FNU FP8 (NO impl Neg!) ---

impl_fp8_common!(
    F8E8M0FNU,
    ScalarDType::F8E8M0FNU,
    FloatSpec::F8_E8M0FNU,
    0xFE,
    0x00,
    0xFF,
    None,
    false,
    true,
    swar_nan_ff_only
);
impl_fp8_common!(
    F8E5M3FNU,
    ScalarDType::F8E5M3FNU,
    FloatSpec::F8_E5M3FNU,
    0xFE,
    0x08,
    0xFF,
    None,
    false,
    false,
    swar_nan_ff_only
);

impl F8E8M0FNU {
    /// Minimum representable power of two: `2^-127` (not zero!).
    pub const ZERO_EXPONENT_MIN: Self = Self(0x00);
    /// Unit scale `2^0 = 1.0`.
    pub const ONE: Self = Self(127);

    #[inline(always)]
    pub const fn is_nan(self) -> bool {
        self.0 == 0xFF
    }

    /// Constructs an `F8E8M0FNU` from an unbiased exponent in `-127..=127` (clamped).
    pub const fn from_unbiased_exp(exp: i16) -> Self {
        if exp < -127 {
            Self(0)
        } else if exp > 127 {
            Self(0xFE)
        } else {
            Self((exp + 127) as u8)
        }
    }

    /// Returns `Some(unbiased_exp)` in `-127..=127`, or `None` if `NaN` (`0xFF`).
    pub const fn unbiased_exp(self) -> Option<i16> {
        if self.0 == 0xFF {
            None
        } else {
            Some(self.0 as i16 - 127)
        }
    }

    /// Exact pure-integer conversion to `f32` (`2^exp` or canonical `qNaN`, 2 ALU ops).
    #[inline(always)]
    pub const fn to_f32_pow2(self) -> f32 {
        match self.0 {
            0x00 => f32::from_bits(0x0040_0000), // 2^-127 (f32 subnormal)
            0xFF => f32::from_bits(GenericSoftFloatEngine::CANONICAL_QNAN_F32_BITS),
            e => f32::from_bits((e as u32) << 23),
        }
    }

    /// Computes ceiling power-of-two scale for a positive `amax`.
    pub const fn from_f32_ceil_pow2(amax: f32) -> Self {
        let bits = amax.to_bits();
        let exp = ((bits >> 23) & 0xFF) as i32;
        let frac = bits & 0x007F_FFFF;
        if exp == 0xFF {
            return if frac != 0 { Self::NAN } else { Self::MAX };
        }
        if (bits & 0x7FFF_FFFF) == 0 {
            return Self::ZERO_EXPONENT_MIN;
        }
        let unbiased = if exp == 0 {
            let lz = frac.leading_zeros() as i32 - 8;
            -126 - lz
        } else {
            exp - 127
        };
        let has_frac = if exp == 0 {
            let shifted = frac << (frac.leading_zeros() - 8);
            (shifted & 0x007F_FFFF) != 0
        } else {
            frac != 0
        };
        let ceil_exp = if has_frac { unbiased + 1 } else { unbiased };
        Self::from_unbiased_exp(ceil_exp as i16)
    }
}
