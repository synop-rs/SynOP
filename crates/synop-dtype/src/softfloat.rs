//! `002`: 10-attribute pure-integer `FloatSpec`, `GenericSoftFloatEngine`,
//! `RoundingMode`, and SC11 10-round stateless `Philox4x32`.

use core::fmt;

use crate::format::CompactFloatSpec;

/// Overflow saturation / infinity / NaN policy.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum OverflowPolicy {
    Saturate = 0,
    ToInf = 1,
    ToNan = 2,
}

/// Zero representation policy.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ZeroPolicy {
    SignedZero = 0,
    UnsignedZeroOnly = 1,
    NoZero = 2,
}

/// NaN bit-encoding policy.
#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NanEncoding {
    IeeePayload = 0,
    AllOnesMantissa = 1,
    NegativeZeroSlot = 2,
    MaxExponentAllOnes = 3,
}

/// 16-byte (`align 4`) 10-attribute floating-point specification.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FloatSpec {
    pub exp_bits: u8,
    pub mantissa_bits: u8,
    pub bias: i32,
    pub has_inf: bool,
    pub has_nan: bool,
    pub supports_subnormal: bool,
    pub is_signed: bool,
    pub overflow: OverflowPolicy,
    pub zero: ZeroPolicy,
    pub nan_enc: NanEncoding,
}

const _: () = {
    assert!(core::mem::size_of::<FloatSpec>() == 16);
    assert!(core::mem::align_of::<FloatSpec>() == 4);
    assert!(core::mem::size_of::<PhiloxKey>() == 16);
    assert!(core::mem::align_of::<PhiloxKey>() == 4);
    assert!(core::mem::size_of::<RoundingMode>() == 20);
    assert!(core::mem::align_of::<RoundingMode>() == 4);
};

impl FloatSpec {
    pub const FP4_E2M1FN: Self = Self {
        exp_bits: 2,
        mantissa_bits: 1,
        bias: 1,
        has_inf: false,
        has_nan: false,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::Saturate,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::AllOnesMantissa,
    };

    pub const FP6_E2M3FN: Self = Self {
        exp_bits: 2,
        mantissa_bits: 3,
        bias: 1,
        has_inf: false,
        has_nan: false,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::Saturate,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::AllOnesMantissa,
    };

    pub const FP6_E3M2FN: Self = Self {
        exp_bits: 3,
        mantissa_bits: 2,
        bias: 3,
        has_inf: false,
        has_nan: false,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::Saturate,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::AllOnesMantissa,
    };

    pub const F8_E4M3FN: Self = Self {
        exp_bits: 4,
        mantissa_bits: 3,
        bias: 7,
        has_inf: false,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::Saturate,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::AllOnesMantissa,
    };

    pub const F8_E5M2: Self = Self {
        exp_bits: 5,
        mantissa_bits: 2,
        bias: 15,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const F8_E4M3FNUZ: Self = Self {
        exp_bits: 4,
        mantissa_bits: 3,
        bias: 8,
        has_inf: false,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToNan,
        zero: ZeroPolicy::UnsignedZeroOnly,
        nan_enc: NanEncoding::NegativeZeroSlot,
    };

    pub const F8_E5M2FNUZ: Self = Self {
        exp_bits: 5,
        mantissa_bits: 2,
        bias: 16,
        has_inf: false,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToNan,
        zero: ZeroPolicy::UnsignedZeroOnly,
        nan_enc: NanEncoding::NegativeZeroSlot,
    };

    pub const F8_E8M0FNU: Self = Self {
        exp_bits: 8,
        mantissa_bits: 0,
        bias: 127,
        has_inf: false,
        has_nan: true,
        supports_subnormal: false,
        is_signed: false,
        overflow: OverflowPolicy::Saturate,
        zero: ZeroPolicy::NoZero,
        nan_enc: NanEncoding::MaxExponentAllOnes,
    };

    pub const F8_E5M3FNU: Self = Self {
        exp_bits: 5,
        mantissa_bits: 3,
        bias: 15,
        has_inf: false,
        has_nan: true,
        supports_subnormal: true,
        is_signed: false,
        overflow: OverflowPolicy::Saturate,
        zero: ZeroPolicy::UnsignedZeroOnly,
        nan_enc: NanEncoding::AllOnesMantissa,
    };

    pub const F8_E3M4: Self = Self {
        exp_bits: 3,
        mantissa_bits: 4,
        bias: 3,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const F8_E4M3: Self = Self {
        exp_bits: 4,
        mantissa_bits: 3,
        bias: 7,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const F8_E4M3B11FNUZ: Self = Self {
        exp_bits: 4,
        mantissa_bits: 3,
        bias: 11,
        has_inf: false,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToNan,
        zero: ZeroPolicy::UnsignedZeroOnly,
        nan_enc: NanEncoding::NegativeZeroSlot,
    };

    pub const F16: Self = Self {
        exp_bits: 5,
        mantissa_bits: 10,
        bias: 15,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const BF16: Self = Self {
        exp_bits: 8,
        mantissa_bits: 7,
        bias: 127,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const TF32: Self = Self {
        exp_bits: 8,
        mantissa_bits: 10,
        bias: 127,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const F32: Self = Self {
        exp_bits: 8,
        mantissa_bits: 23,
        bias: 127,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const F64: Self = Self {
        exp_bits: 11,
        mantissa_bits: 52,
        bias: 1023,
        has_inf: true,
        has_nan: true,
        supports_subnormal: true,
        is_signed: true,
        overflow: OverflowPolicy::ToInf,
        zero: ZeroPolicy::SignedZero,
        nan_enc: NanEncoding::IeeePayload,
    };

    pub const fn total_bits(&self) -> u8 {
        (self.is_signed as u8) + self.exp_bits + self.mantissa_bits
    }

    pub const fn is_sub_byte(&self) -> bool {
        self.total_bits() < 8
    }

    pub const fn validate(&self) -> Result<(), SoftFloatError> {
        if self.exp_bits == 0 || self.exp_bits > 15 {
            return Err(SoftFloatError::InvalidExpBits(self.exp_bits));
        }
        if self.mantissa_bits > 52 {
            return Err(SoftFloatError::InvalidMantissaBits(self.mantissa_bits));
        }
        if self.bias < -2048 || self.bias > 2047 {
            return Err(SoftFloatError::BiasOutOfRange(self.bias));
        }
        let total = self.total_bits();
        if total == 0 || total > 64 {
            return Err(SoftFloatError::UnsupportedBitWidth(total));
        }
        if matches!(self.overflow, OverflowPolicy::ToInf) && !self.has_inf {
            return Err(SoftFloatError::IncompatibleOverflowPolicy {
                overflow: self.overflow,
                has_inf: self.has_inf,
                has_nan: self.has_nan,
            });
        }
        if matches!(self.overflow, OverflowPolicy::ToNan) && !self.has_nan {
            return Err(SoftFloatError::IncompatibleOverflowPolicy {
                overflow: self.overflow,
                has_inf: self.has_inf,
                has_nan: self.has_nan,
            });
        }
        if self.has_nan {
            let valid_nan = match self.nan_enc {
                NanEncoding::IeeePayload => self.mantissa_bits > 0,
                NanEncoding::AllOnesMantissa => self.mantissa_bits > 0,
                NanEncoding::NegativeZeroSlot => {
                    self.is_signed && matches!(self.zero, ZeroPolicy::UnsignedZeroOnly)
                }
                NanEncoding::MaxExponentAllOnes => self.mantissa_bits == 0,
            };
            if !valid_nan {
                return Err(SoftFloatError::IncompatibleNanEncoding {
                    nan_enc: self.nan_enc,
                    has_inf: self.has_inf,
                    has_nan: self.has_nan,
                    is_signed: self.is_signed,
                    zero: self.zero,
                    mantissa_bits: self.mantissa_bits,
                });
            }
        }
        Ok(())
    }

    pub const fn to_compact(&self) -> Result<CompactFloatSpec, SoftFloatError> {
        CompactFloatSpec::from_spec(*self)
    }

    pub const fn from_compact(c: CompactFloatSpec) -> Self {
        c.unpack()
    }

    pub const fn canonical_nan_bits(&self) -> Option<u32> {
        if !self.has_nan || self.total_bits() > 32 {
            return None;
        }
        let exp_max = (1u32 << self.exp_bits) - 1;
        let mant_mask = if self.mantissa_bits == 0 {
            0
        } else {
            (1u32 << self.mantissa_bits) - 1
        };
        let bits = match self.nan_enc {
            NanEncoding::IeeePayload => {
                let qbit = 1u32 << (self.mantissa_bits - 1);
                (exp_max << self.mantissa_bits) | qbit
            }
            NanEncoding::AllOnesMantissa => (exp_max << self.mantissa_bits) | mant_mask,
            NanEncoding::NegativeZeroSlot => 1u32 << (self.exp_bits + self.mantissa_bits),
            NanEncoding::MaxExponentAllOnes => exp_max,
        };
        Some(bits)
    }

    pub const fn pos_inf_bits(&self) -> Option<u32> {
        if !self.has_inf || self.total_bits() > 32 {
            return None;
        }
        let exp_max = (1u32 << self.exp_bits) - 1;
        Some(exp_max << self.mantissa_bits)
    }

    pub const fn neg_inf_bits(&self) -> Option<u32> {
        if !self.is_signed {
            return None;
        }
        match self.pos_inf_bits() {
            Some(pos) => Some(pos | (1u32 << (self.exp_bits + self.mantissa_bits))),
            None => None,
        }
    }

    pub const fn max_finite_bits(&self) -> u32 {
        let exp_max = (1u32 << self.exp_bits) - 1;
        let mant_mask = if self.mantissa_bits == 0 {
            0
        } else {
            (1u32 << self.mantissa_bits) - 1
        };
        if self.has_inf {
            // Max exponent reserved for Inf/NaN.
            ((exp_max - 1) << self.mantissa_bits) | mant_mask
        } else if !self.has_nan {
            (exp_max << self.mantissa_bits) | mant_mask
        } else {
            match self.nan_enc {
                NanEncoding::AllOnesMantissa => (exp_max << self.mantissa_bits) | (mant_mask - 1),
                NanEncoding::NegativeZeroSlot => (exp_max << self.mantissa_bits) | mant_mask,
                NanEncoding::MaxExponentAllOnes => exp_max - 1,
                NanEncoding::IeeePayload => ((exp_max - 1) << self.mantissa_bits) | mant_mask,
            }
        }
    }

    pub const fn default_rounding(&self) -> RoundingMode {
        if !self.is_signed && self.mantissa_bits == 0 && matches!(self.zero, ZeroPolicy::NoZero) {
            RoundingMode::TiesAway
        } else {
            RoundingMode::NearestEven
        }
    }

    pub fn limits(&self) -> Result<FloatSpecLimits, SoftFloatError> {
        self.validate()?;
        if self.total_bits() > 32 {
            return Err(SoftFloatError::UnsupportedBitWidth(self.total_bits()));
        }
        let exp_max = (1i32 << self.exp_bits) - 1;
        let max_exp = if self.has_inf
            || (self.has_nan && matches!(self.nan_enc, NanEncoding::MaxExponentAllOnes))
        {
            (exp_max - 1) - self.bias
        } else {
            exp_max - self.bias
        };
        let min_exp = if matches!(self.zero, ZeroPolicy::NoZero) {
            -self.bias
        } else {
            1 - self.bias
        };
        let min_normal_bits = if matches!(self.zero, ZeroPolicy::NoZero) {
            0
        } else {
            1u32 << self.mantissa_bits
        };
        let max_finite_bits = self.max_finite_bits();
        let lowest_finite_bits = if self.is_signed {
            max_finite_bits | (1u32 << (self.exp_bits + self.mantissa_bits))
        } else {
            0
        };
        let min_subnormal_bits = if self.supports_subnormal && self.mantissa_bits > 0 {
            Some(1)
        } else {
            None
        };
        let max_finite_f32 =
            f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(*self, max_finite_bits));
        let min_normal_f32 =
            f32::from_bits(GenericSoftFloatEngine::decode_validated_to_f32_bits(*self, min_normal_bits));
        Ok(FloatSpecLimits {
            total_bits: self.total_bits(),
            min_exponent: min_exp,
            max_exponent: max_exp,
            min_normal_bits,
            max_finite_bits,
            lowest_finite_bits,
            min_subnormal_bits,
            pos_inf_bits: self.pos_inf_bits(),
            neg_inf_bits: self.neg_inf_bits(),
            canonical_nan_bits: self.canonical_nan_bits(),
            max_finite_f32,
            min_normal_f32,
            default_rounding: self.default_rounding(),
        })
    }
}

/// Rounding mode for software floating-point and quantization conversions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RoundingMode {
    NearestEven,
    TowardZero,
    RoundToOdd,
    TiesAway,
    Stochastic(PhiloxKey),
}

/// 16-byte `#[repr(C)]` stateless Philox key + nonce (ADR-002).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PhiloxKey {
    pub key: [u32; 2],
    pub nonce: [u32; 2],
}

impl PhiloxKey {
    pub const fn new(key: [u32; 2], nonce: [u32; 2]) -> Self {
        Self { key, nonce }
    }

    pub const fn from_u64(seed: u64, nonce: u64) -> Self {
        Self {
            key: [seed as u32, (seed >> 32) as u32],
            nonce: [nonce as u32, (nonce >> 32) as u32],
        }
    }

    pub const fn with_nonce(self, nonce: u64) -> Self {
        Self {
            key: self.key,
            nonce: [nonce as u32, (nonce >> 32) as u32],
        }
    }

    pub const fn fold_in(self, tag: u64) -> Self {
        let out = Philox4x32::eval_10(
            self.key,
            [
                self.nonce[0],
                self.nonce[1],
                tag as u32,
                (tag >> 32) as u32,
            ],
        );
        Self {
            key: [out[0], out[1]],
            nonce: [out[2], out[3]],
        }
    }
}

/// SC11 10-round stateless counter-based PRNG `Philox4x32-10`.
#[derive(Debug, Clone, Copy, Default)]
pub struct Philox4x32;

impl Philox4x32 {
    pub const ROUNDS: u32 = 10;
    pub const M0: u32 = 0xD251_1F53;
    pub const M1: u32 = 0xCD9E_8D57;
    pub const W0: u32 = 0x9E37_79B9;
    pub const W1: u32 = 0xBB67_AE85;

    #[inline]
    pub const fn round(ctr: [u32; 4], key: [u32; 2]) -> [u32; 4] {
        let p0 = (Self::M0 as u64).wrapping_mul(ctr[0] as u64);
        let p1 = (Self::M1 as u64).wrapping_mul(ctr[2] as u64);
        let lo0 = p0 as u32;
        let hi0 = (p0 >> 32) as u32;
        let lo1 = p1 as u32;
        let hi1 = (p1 >> 32) as u32;
        [hi1 ^ ctr[1] ^ key[0], lo1, hi0 ^ ctr[3] ^ key[1], lo0]
    }

    #[inline]
    pub const fn eval_10(mut key: [u32; 2], mut ctr: [u32; 4]) -> [u32; 4] {
        let mut r = 0u32;
        while r < Self::ROUNDS {
            ctr = Self::round(ctr, key);
            key[0] = key[0].wrapping_add(Self::W0);
            key[1] = key[1].wrapping_add(Self::W1);
            r += 1;
        }
        ctr
    }

    #[inline]
    pub const fn sample_4(pk: PhiloxKey, block_idx: u64) -> [u32; 4] {
        let ctr = [
            block_idx as u32,
            (block_idx >> 32) as u32,
            pk.nonce[0],
            pk.nonce[1],
        ];
        Self::eval_10(pk.key, ctr)
    }

    #[inline]
    pub const fn sample_u32(pk: PhiloxKey, elem_idx: u64) -> u32 {
        let block = Self::sample_4(pk, elem_idx >> 2);
        block[(elem_idx & 3) as usize]
    }

    #[inline]
    pub fn sample_unit_f32(pk: PhiloxKey, elem_idx: u64) -> f32 {
        // Uniform [0.0, 1.0) using upper 24 random bits.
        let r24 = Self::sample_u32(pk, elem_idx) >> 8;
        (r24 as f32) * (1.0f32 / 16_777_216.0f32)
    }
}

/// Computed numerical limits for a [`FloatSpec`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FloatSpecLimits {
    pub total_bits: u8,
    pub min_exponent: i32,
    pub max_exponent: i32,
    pub min_normal_bits: u32,
    pub max_finite_bits: u32,
    pub lowest_finite_bits: u32,
    pub min_subnormal_bits: Option<u32>,
    pub pos_inf_bits: Option<u32>,
    pub neg_inf_bits: Option<u32>,
    pub canonical_nan_bits: Option<u32>,
    pub max_finite_f32: f32,
    pub min_normal_f32: f32,
    pub default_rounding: RoundingMode,
}

/// Errors produced by [`FloatSpec`] validation and [`GenericSoftFloatEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SoftFloatError {
    InvalidExpBits(u8),
    InvalidMantissaBits(u8),
    BiasOutOfRange(i32),
    UnsupportedBitWidth(u8),
    IncompatibleOverflowPolicy {
        overflow: OverflowPolicy,
        has_inf: bool,
        has_nan: bool,
    },
    IncompatibleNanEncoding {
        nan_enc: NanEncoding,
        has_inf: bool,
        has_nan: bool,
        is_signed: bool,
        zero: ZeroPolicy,
        mantissa_bits: u8,
    },
    InvalidCompactEncoding(u32),
    SliceLengthMismatch {
        src_len: usize,
        dst_len: usize,
    },
}

impl fmt::Display for SoftFloatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidExpBits(b) => write!(f, "invalid exponent bit width: {b}"),
            Self::InvalidMantissaBits(b) => write!(f, "invalid mantissa bit width: {b}"),
            Self::BiasOutOfRange(b) => write!(f, "exponent bias out of range: {b}"),
            Self::UnsupportedBitWidth(b) => write!(f, "unsupported float bit width: {b}"),
            Self::IncompatibleOverflowPolicy { .. } => write!(f, "incompatible overflow policy"),
            Self::IncompatibleNanEncoding { .. } => write!(f, "incompatible NaN encoding"),
            Self::InvalidCompactEncoding(raw) => {
                write!(f, "invalid CompactFloatSpec raw bits: 0x{raw:08X}")
            }
            Self::SliceLengthMismatch { src_len, dst_len } => {
                write!(f, "slice length mismatch: src={src_len}, dst={dst_len}")
            }
        }
    }
}

impl core::error::Error for SoftFloatError {}

/// Pure-integer software floating-point conversion engine (zero FPU/MXCSR/FPCR dependency).
#[derive(Debug, Clone, Copy, Default)]
pub struct GenericSoftFloatEngine;

impl GenericSoftFloatEngine {
    pub const CANONICAL_QNAN_F32_BITS: u32 = 0x7FC0_0000;
    pub const CANONICAL_QNAN_F64_BITS: u64 = 0x7FF8_0000_0000_0000;

    /// Pure-integer `f64 -> f32` round-to-odd eliminating double rounding before narrowing.
    pub const fn round_to_odd_f64_to_f32_bits(f64_bits: u64) -> u32 {
        let sign = ((f64_bits >> 63) as u32) << 31;
        let exp64 = ((f64_bits >> 52) & 0x7FF) as i32;
        let frac64 = f64_bits & 0x000F_FFFF_FFFF_FFFF;

        if exp64 == 0x7FF {
            if frac64 != 0 {
                return Self::CANONICAL_QNAN_F32_BITS;
            }
            return sign | 0x7F80_0000;
        }
        if exp64 == 0 && frac64 == 0 {
            return sign;
        }

        let (unbiased_exp, sig64) = if exp64 == 0 {
            let lz = frac64.leading_zeros() as i32 - 11;
            (-1022 - lz, frac64 << lz)
        } else {
            (exp64 - 1023, (1u64 << 52) | frac64)
        };

        let exp32 = unbiased_exp + 127;
        if exp32 >= 255 {
            // Overflow: in round-to-odd, clamp to max finite or Inf? For exact f64->f32->narrow,
            // Inf is exact when value >= 2^128.
            return sign | 0x7F80_0000;
        }
        if exp32 <= 0 {
            let shift = (1 - exp32) as u32 + 29;
            if shift >= 64 {
                // Non-zero tiny magnitude: round-to-odd sets LSB to 1 (min subnormal).
                return sign | 1;
            }
            let sticky = (sig64 & ((1u64 << shift) - 1)) != 0;
            let mant = (sig64 >> shift) as u32;
            let rounded = if sticky { mant | 1 } else { mant };
            return sign | rounded;
        }

        // Normal f32: shift right by 29 bits (52 - 23).
        let sticky = (sig64 & ((1u64 << 29) - 1)) != 0;
        let mant = ((sig64 >> 29) as u32) & 0x007F_FFFF;
        let rounded_mant = if sticky { mant | 1 } else { mant };
        sign | ((exp32 as u32) << 23) | rounded_mant
    }

    pub fn encode_from_f32_bits(
        spec: FloatSpec,
        bits: u32,
        mode: RoundingMode,
        idx: u64,
    ) -> Result<u32, SoftFloatError> {
        spec.validate()?;
        if spec.total_bits() > 32 {
            return Err(SoftFloatError::UnsupportedBitWidth(spec.total_bits()));
        }
        Ok(Self::encode_validated_f32_bits(spec, bits, mode, idx))
    }

    pub fn decode_to_f32_bits(spec: FloatSpec, raw: u32) -> Result<u32, SoftFloatError> {
        spec.validate()?;
        if spec.total_bits() > 32 {
            return Err(SoftFloatError::UnsupportedBitWidth(spec.total_bits()));
        }
        Ok(Self::decode_validated_to_f32_bits(spec, raw))
    }

    pub fn encode_from_f32(
        spec: FloatSpec,
        val: f32,
        mode: RoundingMode,
        idx: u64,
    ) -> Result<u32, SoftFloatError> {
        Self::encode_from_f32_bits(spec, val.to_bits(), mode, idx)
    }

    pub fn decode_to_f32(spec: FloatSpec, raw: u32) -> Result<f32, SoftFloatError> {
        Ok(f32::from_bits(Self::decode_to_f32_bits(spec, raw)?))
    }

    pub fn encode_from_f64(
        spec: FloatSpec,
        val: f64,
        mode: RoundingMode,
        idx: u64,
    ) -> Result<u32, SoftFloatError> {
        let f32_bits = Self::round_to_odd_f64_to_f32_bits(val.to_bits());
        Self::encode_from_f32_bits(spec, f32_bits, mode, idx)
    }

    pub const fn is_nan_bits(spec: FloatSpec, raw: u32) -> bool {
        if !spec.has_nan || spec.total_bits() > 32 {
            return false;
        }
        let width_mask = if spec.total_bits() == 32 {
            u32::MAX
        } else {
            (1u32 << spec.total_bits()) - 1
        };
        let v = raw & width_mask;
        let exp_max = (1u32 << spec.exp_bits) - 1;
        let mant_mask = if spec.mantissa_bits == 0 {
            0
        } else {
            (1u32 << spec.mantissa_bits) - 1
        };
        let exp = (v >> spec.mantissa_bits) & exp_max;
        let mant = v & mant_mask;
        match spec.nan_enc {
            NanEncoding::IeeePayload => exp == exp_max && mant != 0,
            NanEncoding::AllOnesMantissa => exp == exp_max && mant == mant_mask,
            NanEncoding::NegativeZeroSlot => {
                let sign_bit = 1u32 << (spec.exp_bits + spec.mantissa_bits);
                v == sign_bit
            }
            NanEncoding::MaxExponentAllOnes => exp == exp_max,
        }
    }

    pub const fn is_inf_bits(spec: FloatSpec, raw: u32) -> bool {
        if !spec.has_inf || spec.total_bits() > 32 {
            return false;
        }
        let exp_max = (1u32 << spec.exp_bits) - 1;
        let mant_mask = if spec.mantissa_bits == 0 {
            0
        } else {
            (1u32 << spec.mantissa_bits) - 1
        };
        let exp = (raw >> spec.mantissa_bits) & exp_max;
        let mant = raw & mant_mask;
        exp == exp_max && mant == 0
    }

    pub const fn is_zero_bits(spec: FloatSpec, raw: u32) -> bool {
        if matches!(spec.zero, ZeroPolicy::NoZero) || spec.total_bits() > 32 {
            return false;
        }
        let mag_mask = (1u32 << (spec.exp_bits + spec.mantissa_bits)) - 1;
        let mag = raw & mag_mask;
        if mag != 0 {
            return false;
        }
        if matches!(spec.nan_enc, NanEncoding::NegativeZeroSlot) && spec.has_nan {
            // Sign bit set with mag == 0 is NaN, not zero.
            let sign_bit = 1u32 << (spec.exp_bits + spec.mantissa_bits);
            (raw & sign_bit) == 0
        } else {
            true
        }
    }

    pub fn encode_slice_f32(
        spec: FloatSpec,
        src: &[f32],
        dst: &mut [u32],
        mode: RoundingMode,
    ) -> Result<(), SoftFloatError> {
        spec.validate()?;
        if spec.total_bits() > 32 {
            return Err(SoftFloatError::UnsupportedBitWidth(spec.total_bits()));
        }
        if src.len() != dst.len() {
            return Err(SoftFloatError::SliceLengthMismatch {
                src_len: src.len(),
                dst_len: dst.len(),
            });
        }
        for (i, (&v, out)) in src.iter().zip(dst.iter_mut()).enumerate() {
            *out = Self::encode_validated_f32_bits(spec, v.to_bits(), mode, i as u64);
        }
        Ok(())
    }

    pub fn decode_slice_to_f32(
        spec: FloatSpec,
        src: &[u32],
        dst: &mut [f32],
    ) -> Result<(), SoftFloatError> {
        spec.validate()?;
        if spec.total_bits() > 32 {
            return Err(SoftFloatError::UnsupportedBitWidth(spec.total_bits()));
        }
        if src.len() != dst.len() {
            return Err(SoftFloatError::SliceLengthMismatch {
                src_len: src.len(),
                dst_len: dst.len(),
            });
        }
        for (&raw, out) in src.iter().zip(dst.iter_mut()) {
            *out = f32::from_bits(Self::decode_validated_to_f32_bits(spec, raw));
        }
        Ok(())
    }

    /// Internal fast path for already-validated specs (`total_bits <= 32`).
    pub(crate) const fn encode_validated_f32_bits(
        spec: FloatSpec,
        bits: u32,
        mode: RoundingMode,
        idx: u64,
    ) -> u32 {
        // Fast identity for F32.
        if spec.exp_bits == 8
            && spec.mantissa_bits == 23
            && spec.bias == 127
            && spec.is_signed
            && spec.has_inf
            && spec.has_nan
            && matches!(spec.zero, ZeroPolicy::SignedZero)
        {
            return bits;
        }

        let sign = (bits >> 31) & 1;
        let exp32 = ((bits >> 23) & 0xFF) as i32;
        let frac32 = bits & 0x007F_FFFF;

        let sign_shift = spec.exp_bits + spec.mantissa_bits;
        let sign_bit = if spec.is_signed { sign << sign_shift } else { 0 };
        let nan_bits = match spec.canonical_nan_bits() {
            Some(n) => n,
            None => spec.max_finite_bits(),
        };

        // 1. NaN / Inf inputs.
        if exp32 == 0xFF {
            if frac32 != 0 {
                return nan_bits;
            }
            // Input is +/-Inf.
            if !spec.is_signed && sign != 0 {
                return if matches!(spec.zero, ZeroPolicy::NoZero) {
                    0
                } else {
                    0
                };
            }
            return match spec.overflow {
                OverflowPolicy::ToInf => match spec.pos_inf_bits() {
                    Some(p) => sign_bit | p,
                    None => sign_bit | spec.max_finite_bits(),
                },
                OverflowPolicy::Saturate => sign_bit | spec.max_finite_bits(),
                OverflowPolicy::ToNan => nan_bits,
            };
        }

        // 2. Unsigned format receiving negative finite value -> clamp to min (0).
        if !spec.is_signed && sign != 0 {
            return 0;
        }

        // 3. Zero input.
        if exp32 == 0 && frac32 == 0 {
            if matches!(spec.zero, ZeroPolicy::NoZero) {
                return 0;
            }
            return match spec.zero {
                ZeroPolicy::SignedZero => sign_bit,
                ZeroPolicy::UnsignedZeroOnly | ZeroPolicy::NoZero => 0,
            };
        }

        // 4. Normalize input f32 to (unbiased_exp, sig24 with implicit 1 at bit 23).
        let (unbiased_exp, sig24) = if exp32 == 0 {
            let lz = frac32.leading_zeros() as i32 - 8;
            (-126 - lz, frac32 << lz)
        } else {
            (exp32 - 127, (1u32 << 23) | frac32)
        };

        // 5. Special case: pure-exponent scale-only format (e.g., F8E8M0FNU: mantissa=0, NoZero).
        if spec.mantissa_bits == 0 && matches!(spec.zero, ZeroPolicy::NoZero) {
            let exp_max = (1i32 << spec.exp_bits) - 1;
            let max_valid = if spec.has_nan { exp_max - 1 } else { exp_max };
            let mut biased = unbiased_exp + spec.bias;
            // Fractional part is frac23 = sig24 & 0x7F_FFFF (value = 2^unbiased_exp * (1 + frac23 / 2^23)).
            let rem = sig24 & 0x007F_FFFF;
            let inc = round_increment(0, rem, 23, mode, idx);
            biased += inc as i32;
            if biased < 0 {
                return 0;
            }
            if biased > max_valid {
                return match spec.overflow {
                    OverflowPolicy::Saturate => max_valid as u32,
                    OverflowPolicy::ToNan => nan_bits,
                    OverflowPolicy::ToInf => max_valid as u32,
                };
            }
            return biased as u32;
        }

        // 6. General mantissa > 0 formats.
        let target_biased = unbiased_exp + spec.bias;
        let m_bits = spec.mantissa_bits as u32;
        let mant_mask = (1u32 << m_bits) - 1;
        let exp_max = (1i32 << spec.exp_bits) - 1;

        let (mut out_exp, mut out_mant) = if target_biased <= 0 {
            if !spec.supports_subnormal {
                return match spec.zero {
                    ZeroPolicy::SignedZero => sign_bit,
                    ZeroPolicy::UnsignedZeroOnly | ZeroPolicy::NoZero => 0,
                };
            }
            // Subnormal shift: we need bit 23 aligned to bit (m_bits - 1) shifted right by (1 - target_biased).
            let rshift = (1 - target_biased) as u32 + (23 - m_bits);
            if rshift >= 32 {
                // Value is smaller than 2^-32 of min subnormal.
                let inc = round_increment(0, 1, 31, mode, idx);
                if inc != 0 {
                    (0i32, 1u32)
                } else {
                    return match spec.zero {
                        ZeroPolicy::SignedZero => sign_bit,
                        ZeroPolicy::UnsignedZeroOnly | ZeroPolicy::NoZero => 0,
                    };
                }
            } else {
                let q = sig24 >> rshift;
                let rem = sig24 & ((1u32 << rshift) - 1);
                let inc = round_increment(q & 1, rem, rshift, mode, idx);
                let rounded = q + inc;
                if rounded > mant_mask {
                    (1i32, 0u32)
                } else if rounded == 0 {
                    return match spec.zero {
                        ZeroPolicy::SignedZero => sign_bit,
                        ZeroPolicy::UnsignedZeroOnly | ZeroPolicy::NoZero => 0,
                    };
                } else {
                    (0i32, rounded)
                }
            }
        } else {
            let rshift = 23 - m_bits;
            if rshift == 0 {
                (target_biased, sig24 & mant_mask)
            } else {
                let q = (sig24 >> rshift) & mant_mask;
                let rem = sig24 & ((1u32 << rshift) - 1);
                let inc = round_increment(q & 1, rem, rshift, mode, idx);
                let rounded = q + inc;
                if rounded > mant_mask {
                    (target_biased + 1, 0u32)
                } else {
                    (target_biased, rounded)
                }
            }
        };

        // 7. Check overflow against spec max finite encoding.
        let max_f = spec.max_finite_bits();
        let max_f_exp = ((max_f >> m_bits) & (exp_max as u32)) as i32;
        let max_f_mant = max_f & mant_mask;

        if out_exp > max_f_exp || (out_exp == max_f_exp && out_mant > max_f_mant) {
            return match spec.overflow {
                OverflowPolicy::Saturate => sign_bit | max_f,
                OverflowPolicy::ToInf => match spec.pos_inf_bits() {
                    Some(p) => sign_bit | p,
                    None => sign_bit | max_f,
                },
                OverflowPolicy::ToNan => nan_bits,
            };
        }

        if out_exp == 0 && out_mant == 0 {
            return match spec.zero {
                ZeroPolicy::SignedZero => sign_bit,
                ZeroPolicy::UnsignedZeroOnly | ZeroPolicy::NoZero => 0,
            };
        }

        // Guard against exp < 0 (already handled above).
        if out_exp < 0 {
            out_exp = 0;
            out_mant = 0;
        }
        sign_bit | ((out_exp as u32) << m_bits) | (out_mant & mant_mask)
    }

    /// Internal fast path decoding any validated `<= 32`-bit spec to canonical `f32` bits.
    pub(crate) const fn decode_validated_to_f32_bits(spec: FloatSpec, raw: u32) -> u32 {
        if spec.exp_bits == 8
            && spec.mantissa_bits == 23
            && spec.bias == 127
            && spec.is_signed
            && spec.has_inf
            && spec.has_nan
            && matches!(spec.zero, ZeroPolicy::SignedZero)
        {
            if (raw & 0x7F80_0000) == 0x7F80_0000 && (raw & 0x007F_FFFF) != 0 {
                return Self::CANONICAL_QNAN_F32_BITS;
            }
            return raw;
        }

        if Self::is_nan_bits(spec, raw) {
            return Self::CANONICAL_QNAN_F32_BITS;
        }

        let sign_shift = spec.exp_bits + spec.mantissa_bits;
        let sign = if spec.is_signed {
            ((raw >> sign_shift) & 1) << 31
        } else {
            0
        };

        if Self::is_inf_bits(spec, raw) {
            return sign | 0x7F80_0000;
        }
        if Self::is_zero_bits(spec, raw) {
            return sign;
        }

        let exp_max = (1u32 << spec.exp_bits) - 1;
        let m_bits = spec.mantissa_bits as u32;
        let mant_mask = if m_bits == 0 { 0 } else { (1u32 << m_bits) - 1 };
        let exp_field = ((raw >> m_bits) & exp_max) as i32;
        let mant_field = raw & mant_mask;

        // Scale-only pure-exponent (e.g., F8E8M0FNU): value = 2^(exp_field - bias).
        if m_bits == 0 && matches!(spec.zero, ZeroPolicy::NoZero) {
            let unbiased = exp_field - spec.bias;
            let f32_exp = unbiased + 127;
            if f32_exp <= 0 {
                // Subnormal f32: 2^(unbiased) = 2^-126 * 2^(unbiased + 126).
                let shift = (23 + unbiased + 126) as i32;
                if shift < 0 {
                    return 0;
                }
                return 1u32 << (shift as u32);
            }
            if f32_exp >= 255 {
                return 0x7F80_0000;
            }
            return (f32_exp as u32) << 23;
        }

        if exp_field == 0 {
            // Subnormal in source format: value = mant_field * 2^(1 - bias - m_bits).
            let lz = mant_field.leading_zeros() as i32;
            let msb_pos = 31 - lz; // 0..m_bits-1
            let unbiased = (1 - spec.bias) - (m_bits as i32 - msb_pos);
            let norm_mant = (mant_field << (23 - msb_pos as u32)) & 0x007F_FFFF;
            let f32_exp = unbiased + 127;
            if f32_exp <= 0 {
                let shift = (1 - f32_exp) as u32;
                if shift >= 24 {
                    return sign;
                }
                let sig = (1u32 << 23) | norm_mant;
                return sign | (sig >> shift);
            }
            return sign | ((f32_exp as u32) << 23) | norm_mant;
        }

        // Normal in source format.
        let unbiased = exp_field - spec.bias;
        let f32_exp = unbiased + 127;
        let f32_mant = mant_field << (23 - m_bits);
        if f32_exp <= 0 {
            let shift = (1 - f32_exp) as u32;
            if shift >= 24 {
                return sign;
            }
            let sig = (1u32 << 23) | f32_mant;
            return sign | (sig >> shift);
        }
        if f32_exp >= 255 {
            return sign | 0x7F80_0000;
        }
        sign | ((f32_exp as u32) << 23) | f32_mant
    }
}

/// Pure-integer rounding increment (`0` or `1`) for `rem` in `[0, 2^rshift)`.
#[inline]
const fn round_increment(
    lsb: u32,
    rem: u32,
    rshift: u32,
    mode: RoundingMode,
    elem_idx: u64,
) -> u32 {
    if rem == 0 || rshift == 0 {
        return 0;
    }
    let half = 1u32 << (rshift - 1);
    match mode {
        RoundingMode::TowardZero => 0,
        RoundingMode::NearestEven => {
            if rem > half || (rem == half && lsb != 0) {
                1
            } else {
                0
            }
        }
        RoundingMode::TiesAway => {
            if rem >= half {
                1
            } else {
                0
            }
        }
        RoundingMode::RoundToOdd => {
            // Round to odd: if rem != 0 and lsb == 0, increment to make odd.
            if lsb == 0 {
                1
            } else {
                0
            }
        }
        RoundingMode::Stochastic(pk) => {
            let rand_u32 = Philox4x32::sample_u32(pk, elem_idx);
            let thresh = rand_u32 >> (32 - rshift);
            if rem > thresh {
                1
            } else {
                0
            }
        }
    }
}
