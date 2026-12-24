//! Extended PyTorch & IEEE-754 scalar types (`F128`, `Complex32`, `Complex256`,
//! `QInt8`, `QUInt8`, `QInt32`), unified [`ScalarElement`] trait across all 33
//! [`ScalarDType`]s, and `#![no_std]` universal dense byte-slice casting.

use core::fmt;
use core::ops::{Add, Div, Mul, Neg, Sub};

use crate::format::{DTypeFormatError, ScalarDType};
use crate::fp8::{
    F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E5M3FNU, F8E8M0FNU,
};
use crate::scalar::{Complex128, Complex64, ScalarCodec, BF16, F16, TF32};

// ============================================================================
// 1. IEEE-754 binary128 Quad Precision `F128` (16B, pure u128 no_std, 0 unsafe)
// ============================================================================

/// IEEE-754 `binary128` quad-precision floating-point value (1 sign + 15 exp + 112 mantissa, bias 16383).
#[repr(transparent)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct F128(pub u128);

impl F128 {
    pub const SIGN_MASK: u128 = 1u128 << 127;
    pub const EXP_MASK: u128 = 0x7FFFu128 << 112;
    pub const MANT_MASK: u128 = (1u128 << 112) - 1;
    pub const IMPLICIT_BIT: u128 = 1u128 << 112;
    pub const EXP_BIAS: i32 = 16_383;
    pub const EXP_MAX: u32 = 0x7FFF;

    pub const ZERO: Self = Self(0);
    pub const ONE: Self = Self((16_383u128) << 112);
    pub const NEG_ONE: Self = Self(Self::SIGN_MASK | ((16_383u128) << 112));
    pub const INFINITY: Self = Self(Self::EXP_MASK);
    pub const NEG_INFINITY: Self = Self(Self::SIGN_MASK | Self::EXP_MASK);
    pub const NAN: Self = Self(Self::EXP_MASK | (1u128 << 111));

    #[inline]
    pub const fn from_bits(bits: u128) -> Self {
        Self(bits)
    }

    #[inline]
    pub const fn to_bits(self) -> u128 {
        self.0
    }

    #[inline]
    pub const fn sign_bit(self) -> bool {
        (self.0 >> 127) != 0
    }

    #[inline]
    pub const fn raw_exp(self) -> u32 {
        ((self.0 >> 112) & 0x7FFF) as u32
    }

    #[inline]
    pub const fn raw_mant(self) -> u128 {
        self.0 & Self::MANT_MASK
    }

    #[inline]
    pub const fn is_nan(self) -> bool {
        self.raw_exp() == Self::EXP_MAX && self.raw_mant() != 0
    }

    #[inline]
    pub const fn is_infinite(self) -> bool {
        self.raw_exp() == Self::EXP_MAX && self.raw_mant() == 0
    }

    #[inline]
    pub const fn is_zero(self) -> bool {
        (self.0 & !Self::SIGN_MASK) == 0
    }

    #[inline]
    pub const fn abs(self) -> Self {
        Self(self.0 & !Self::SIGN_MASK)
    }

    /// Exact lossless conversion from IEEE-754 `f64` to IEEE-754 `binary128`.
    pub const fn from_f64(v: f64) -> Self {
        let bits = v.to_bits();
        let sign = ((bits >> 63) as u128) << 127;
        let exp = ((bits >> 52) & 0x7FF) as u32;
        let mant = bits & ((1u64 << 52) - 1);
        if exp == 0x7FF {
            if mant == 0 {
                return Self(sign | Self::EXP_MASK);
            }
            return Self(sign | Self::EXP_MASK | (1u128 << 111) | ((mant as u128) << 60));
        }
        if exp == 0 {
            if mant == 0 {
                return Self(sign);
            }
            // Subnormal f64 becomes normal f128!
            let lz = mant.leading_zeros() as i32; // >= 12 since mant < 2^52
            let shift = lz - 11; // shifts MSB to bit 52
            let norm_mant = ((mant << shift) & ((1u64 << 52) - 1)) as u128;
            let new_exp = (Self::EXP_BIAS - 1022 - shift) as u128;
            return Self(sign | (new_exp << 112) | (norm_mant << 60));
        }
        let new_exp = ((exp as i32 - 1023) + Self::EXP_BIAS) as u128;
        Self(sign | (new_exp << 112) | ((mant as u128) << 60))
    }

    /// Exact IEEE-754 round-to-nearest-even conversion from `binary128` to `f64`.
    pub const fn to_f64(self) -> f64 {
        let sign = ((self.0 >> 127) as u64) << 63;
        let exp = self.raw_exp();
        let mant = self.raw_mant();
        if exp == Self::EXP_MAX {
            if mant == 0 {
                return f64::from_bits(sign | (0x7FFu64 << 52));
            }
            return f64::from_bits(sign | (0x7FFu64 << 52) | (1u64 << 51) | ((mant >> 60) as u64));
        }
        if exp == 0 && mant == 0 {
            return f64::from_bits(sign);
        }
        let unbiased = (exp as i32) - Self::EXP_BIAS;
        let f64_exp = unbiased + 1023;
        if f64_exp >= 0x7FF {
            return f64::from_bits(sign | (0x7FFu64 << 52));
        }
        if f64_exp <= 0 {
            // Subnormal or underflow to zero
            let shift = (1 - f64_exp) as u32;
            if shift > 53 {
                return f64::from_bits(sign);
            }
            let full = Self::IMPLICIT_BIT | mant; // bit 112 set
            let total_rshift = 60 + shift;
            let quot = (full >> total_rshift) as u64;
            let rem_mask = (1u128 << total_rshift) - 1;
            let rem = full & rem_mask;
            let half = 1u128 << (total_rshift - 1);
            let rounded = if rem > half || (rem == half && (quot & 1) != 0) {
                quot + 1
            } else {
                quot
            };
            return f64::from_bits(sign | rounded);
        }
        // Normal f64: round mantissa (112 -> 52 bits, drop low 60 bits)
        let top52 = (mant >> 60) as u64;
        let low60 = mant & ((1u128 << 60) - 1);
        let half = 1u128 << 59;
        let mut rounded_m = if low60 > half || (low60 == half && (top52 & 1) != 0) {
            top52 + 1
        } else {
            top52
        };
        let mut final_e = f64_exp as u64;
        if rounded_m >= (1u64 << 52) {
            rounded_m = 0;
            final_e += 1;
            if final_e >= 0x7FF {
                return f64::from_bits(sign | (0x7FFu64 << 52));
            }
        }
        f64::from_bits(sign | (final_e << 52) | rounded_m)
    }

    #[inline]
    pub const fn from_f32(v: f32) -> Self {
        Self::from_f64(v as f64)
    }

    #[inline]
    pub const fn to_f32(self) -> f32 {
        self.to_f64() as f32
    }

    /// Exact conversion from `i128` to `F128` (lossless up to 113-bit magnitude, RNE beyond).
    pub const fn from_i128(v: i128) -> Self {
        if v == 0 {
            return Self::ZERO;
        }
        let sign = v < 0;
        let mag = v.unsigned_abs();
        Self::from_u128_signed(sign, mag)
    }

    pub const fn from_u128(v: u128) -> Self {
        if v == 0 {
            return Self::ZERO;
        }
        Self::from_u128_signed(false, v)
    }

    const fn from_u128_signed(sign: bool, mag: u128) -> Self {
        let sign_bits = if sign { Self::SIGN_MASK } else { 0 };
        let msb = 127 - mag.leading_zeros() as i32;
        let exp = (msb + Self::EXP_BIAS) as u128;
        if msb <= 112 {
            let mant = (mag << (112 - msb)) & Self::MANT_MASK;
            Self(sign_bits | (exp << 112) | mant)
        } else {
            let rshift = (msb - 112) as u32;
            let q = mag >> rshift;
            let rem = mag & ((1u128 << rshift) - 1);
            let half = 1u128 << (rshift - 1);
            let mut rounded = if rem > half || (rem == half && (q & 1) != 0) {
                q + 1
            } else {
                q
            };
            let mut e = exp;
            if rounded >= (1u128 << 113) {
                rounded >>= 1;
                e += 1;
            }
            Self(sign_bits | (e << 112) | (rounded & Self::MANT_MASK))
        }
    }

    /// Unpacks finite non-zero `F128` into `(sign, unbiased_exp, sig_at_bit_112)`.
    fn unpack_finite(self) -> (bool, i32, u128) {
        let sign = self.sign_bit();
        let raw_e = self.raw_exp();
        let mant = self.raw_mant();
        if raw_e == 0 {
            let lz = mant.leading_zeros() as i32; // mant != 0
            let shift = lz - 15; // bring MSB to bit 112
            let sig = mant << shift;
            let exp = 1 - Self::EXP_BIAS - shift;
            (sign, exp, sig)
        } else {
            (sign, (raw_e as i32) - Self::EXP_BIAS, Self::IMPLICIT_BIT | mant)
        }
    }

    /// Packs `(sign, unbiased_exp, sig_with_3_guard_bits_at_bit_115)` with IEEE RNE rounding.
    fn pack_rne(sign: bool, mut exp: i32, mut sig: u128) -> Self {
        let sign_bits = if sign { Self::SIGN_MASK } else { 0 };
        if sig == 0 {
            return Self(sign_bits);
        }
        // Normalize so MSB is at bit 115 (112 mantissa + 1 implicit + 3 GRS bits).
        let msb = 127 - sig.leading_zeros() as i32;
        if msb > 115 {
            let sh = (msb - 115) as u32;
            let sticky = if (sig & ((1u128 << sh) - 1)) != 0 { 1 } else { 0 };
            sig = (sig >> sh) | sticky;
            exp += sh as i32;
        } else if msb < 115 {
            let sh = (115 - msb) as u32;
            sig <<= sh;
            exp -= sh as i32;
        }
        let biased = exp + Self::EXP_BIAS;
        if biased <= 0 {
            let sub_sh = (1 - biased) as u32;
            if sub_sh >= 118 {
                return Self(sign_bits);
            }
            let sticky = if (sig & ((1u128 << sub_sh) - 1)) != 0 { 1 } else { 0 };
            sig = (sig >> sub_sh) | sticky;
            let grs = sig & 0x7;
            let mut q = sig >> 3;
            if grs > 4 || (grs == 4 && (q & 1) != 0) {
                q += 1;
            }
            if q >= Self::IMPLICIT_BIT {
                return Self(sign_bits | (1u128 << 112));
            }
            return Self(sign_bits | q);
        }
        let grs = sig & 0x7;
        let mut q = sig >> 3;
        if grs > 4 || (grs == 4 && (q & 1) != 0) {
            q += 1;
        }
        let mut final_e = biased;
        if q >= (Self::IMPLICIT_BIT << 1) {
            q >>= 1;
            final_e += 1;
        }
        if final_e >= Self::EXP_MAX as i32 {
            return Self(sign_bits | Self::EXP_MASK);
        }
        Self(sign_bits | ((final_e as u128) << 112) | (q & Self::MANT_MASK))
    }

    /// Exact 112-bit significand IEEE-754 quad addition.
    pub fn add_quad(self, rhs: Self) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        if self.is_infinite() {
            if rhs.is_infinite() && self.sign_bit() != rhs.sign_bit() {
                return Self::NAN;
            }
            return self;
        }
        if rhs.is_infinite() {
            return rhs;
        }
        if self.is_zero() {
            return rhs;
        }
        if rhs.is_zero() {
            return self;
        }
        let (sa, ea, ma) = self.unpack_finite();
        let (sb, eb, mb) = rhs.unpack_finite();
        // Shift into 3 guard bits (bit 115)
        let (sa, ea, ma, sb, eb, mb) = if ea > eb || (ea == eb && ma >= mb) {
            (sa, ea, ma << 3, sb, eb, mb << 3)
        } else {
            (sb, eb, mb << 3, sa, ea, ma << 3)
        };
        let diff = (ea - eb) as u32;
        let mb_aligned = if diff == 0 {
            mb
        } else if diff >= 120 {
            1u128 // pure sticky
        } else {
            let sticky = if (mb & ((1u128 << diff) - 1)) != 0 { 1 } else { 0 };
            (mb >> diff) | sticky
        };
        if sa == sb {
            Self::pack_rne(sa, ea, ma + mb_aligned)
        } else {
            let diff_m = ma - mb_aligned;
            if diff_m == 0 {
                Self::ZERO
            } else {
                Self::pack_rne(sa, ea, diff_m)
            }
        }
    }

    /// Exact 112-bit significand IEEE-754 quad multiplication (via 128×128 -> 256-bit product).
    pub fn mul_quad(self, rhs: Self) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        let out_sign = self.sign_bit() ^ rhs.sign_bit();
        if self.is_infinite() || rhs.is_infinite() {
            if self.is_zero() || rhs.is_zero() {
                return Self::NAN;
            }
            return if out_sign { Self::NEG_INFINITY } else { Self::INFINITY };
        }
        if self.is_zero() || rhs.is_zero() {
            return Self(if out_sign { Self::SIGN_MASK } else { 0 });
        }
        let (_, ea, ma) = self.unpack_finite();
        let (_, eb, mb) = rhs.unpack_finite();
        // ma, mb in [2^112, 2^113). Product in [2^224, 2^226).
        let (hi, lo) = mul_u128_wide(ma, mb);
        // Shift right by 109 so bit 224 lands on bit 115 (112 + 3 GRS).
        // Since 109 < 128: top = (hi << (128 - 109)) | (lo >> 109) = (hi << 19) | (lo >> 109).
        let sticky = if (lo & ((1u128 << 109) - 1)) != 0 { 1u128 } else { 0u128 };
        let sig = (hi << 19) | (lo >> 109) | sticky;
        Self::pack_rne(out_sign, ea + eb, sig)
    }

    /// Exact 112-bit significand IEEE-754 quad division (via binary restoring long division).
    pub fn div_quad(self, rhs: Self) -> Self {
        if self.is_nan() || rhs.is_nan() {
            return Self::NAN;
        }
        let out_sign = self.sign_bit() ^ rhs.sign_bit();
        if self.is_infinite() && rhs.is_infinite() {
            return Self::NAN;
        }
        if self.is_infinite() {
            return if out_sign { Self::NEG_INFINITY } else { Self::INFINITY };
        }
        if rhs.is_infinite() {
            return Self(if out_sign { Self::SIGN_MASK } else { 0 });
        }
        if rhs.is_zero() {
            if self.is_zero() {
                return Self::NAN;
            }
            return if out_sign { Self::NEG_INFINITY } else { Self::INFINITY };
        }
        if self.is_zero() {
            return Self(if out_sign { Self::SIGN_MASK } else { 0 });
        }
        let (_, ea, mut ma) = self.unpack_finite();
        let (_, eb, mb) = rhs.unpack_finite();
        let mut exp = ea - eb;
        if ma < mb {
            ma <<= 1;
            exp -= 1;
        }
        // Compute 116 quotient bits (1 implicit + 112 mantissa + 3 guard/round/sticky).
        let mut q = 0u128;
        let mut rem = ma;
        let steps = core::hint::black_box(115u32);
        let mut i = 0u32;
        while i < steps {
            q <<= 1;
            if rem >= mb {
                rem -= mb;
                q |= 1;
            }
            rem <<= 1;
            i += 1;
        }
        let sticky = if rem != 0 { 1u128 } else { 0u128 };
        let sig = (q << 1) | sticky;
        Self::pack_rne(out_sign, exp, sig)
    }
}

/// Pure `#![no_std]` 128×128 -> 256-bit unsigned multiplication `(hi, lo)`.
fn mul_u128_wide(a: u128, b: u128) -> (u128, u128) {
    let a_lo = a as u64 as u128;
    let a_hi = (a >> 64) as u64 as u128;
    let b_lo = b as u64 as u128;
    let b_hi = (b >> 64) as u64 as u128;

    let p0 = a_lo * b_lo;
    let p1 = a_lo * b_hi;
    let p2 = a_hi * b_lo;
    let p3 = a_hi * b_hi;

    let mid = (p0 >> 64) + (p1 & 0xFFFF_FFFF_FFFF_FFFF) + (p2 & 0xFFFF_FFFF_FFFF_FFFF);
    let lo = (p0 & 0xFFFF_FFFF_FFFF_FFFF) | (mid << 64);
    let hi = p3 + (p1 >> 64) + (p2 >> 64) + (mid >> 64);
    (hi, lo)
}

impl Neg for F128 {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self {
        Self(self.0 ^ Self::SIGN_MASK)
    }
}

impl Add for F128 {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self.add_quad(rhs)
    }
}

impl Sub for F128 {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        self.add_quad(-rhs)
    }
}

impl Mul for F128 {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        self.mul_quad(rhs)
    }
}

impl Div for F128 {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self.div_quad(rhs)
    }
}

impl fmt::Debug for F128 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "F128({:.15e}, 0x{:032X})", self.to_f64(), self.0)
    }
}

// ============================================================================
// 2. Complex32 (torch.complex32), Complex256 (2xF128), and PyTorch QInt8/QUInt8/QInt32
// ============================================================================

/// Half-precision complex number (`torch.complex32` / `chalf`, exact 4B).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Complex32 {
    pub re: F16,
    pub im: F16,
}

impl Complex32 {
    #[inline]
    pub fn from_f32(re: f32, im: f32) -> Self {
        Self {
            re: F16::from_f32(re),
            im: F16::from_f32(im),
        }
    }

    #[inline]
    pub fn to_f32_pair(self) -> (f32, f32) {
        (self.re.to_f32(), self.im.to_f32())
    }
}

/// Quad-precision complex number (`2 × F128`, exact 32B).
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct Complex256 {
    pub re: F128,
    pub im: F128,
}

impl Complex256 {
    #[inline]
    pub const fn new(re: F128, im: F128) -> Self {
        Self { re, im }
    }
}

/// PyTorch `torch.qint8` affine quantized signed 8-bit integer wrapper (1B).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct QInt8(pub i8);

/// PyTorch `torch.quint8` affine quantized unsigned 8-bit integer wrapper (1B).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct QUInt8(pub u8);

/// PyTorch `torch.qint32` affine quantized signed 32-bit accumulator wrapper (4B).
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Default)]
pub struct QInt32(pub i32);

const _: () = {
    assert!(core::mem::size_of::<F128>() == 16);
    assert!(core::mem::size_of::<Complex32>() == 4);
    assert!(core::mem::size_of::<Complex256>() == 32);
    assert!(core::mem::size_of::<QInt8>() == 1);
    assert!(core::mem::size_of::<QUInt8>() == 1);
    assert!(core::mem::size_of::<QInt32>() == 4);
};

// ============================================================================
// 3. Unified `ScalarElement` Trait across ALL 33 `ScalarDType`s (0 unsafe)
// ============================================================================

/// First-class trait unifying every concrete [`ScalarDType`] for typed tensor views,
/// zero-unsafe little-endian serialization, and polymorphic compute kernels.
pub trait ScalarElement: Copy + Send + Sync + 'static {
    const DTYPE: ScalarDType;

    fn zero() -> Self;
    fn one() -> Self;
    fn to_f64_lossy(self) -> f64;
    fn from_f64_lossy(v: f64) -> Self;
    fn encode_le_bytes(self, dst: &mut [u8]);
    fn decode_le_bytes(src: &[u8]) -> Self;

    #[inline]
    fn to_f32_lossy(self) -> f32 {
        self.to_f64_lossy() as f32
    }

    #[inline]
    fn from_f32_lossy(v: f32) -> Self {
        Self::from_f64_lossy(v as f64)
    }
}

impl ScalarElement for bool {
    const DTYPE: ScalarDType = ScalarDType::Bool;
    fn zero() -> Self { false }
    fn one() -> Self { true }
    fn to_f64_lossy(self) -> f64 { if self { 1.0 } else { 0.0 } }
    fn from_f64_lossy(v: f64) -> Self { v != 0.0 }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[0] = u8::from(self); }
    fn decode_le_bytes(src: &[u8]) -> Self { src[0] != 0 }
}

macro_rules! impl_prim_int_scalar {
    ($ty:ty, $dt:expr) => {
        impl ScalarElement for $ty {
            const DTYPE: ScalarDType = $dt;
            fn zero() -> Self { 0 }
            fn one() -> Self { 1 }
            fn to_f64_lossy(self) -> f64 { self as f64 }
            fn from_f64_lossy(v: f64) -> Self { v as $ty }
            fn encode_le_bytes(self, dst: &mut [u8]) {
                let b = self.to_le_bytes();
                dst[..b.len()].copy_from_slice(&b);
            }
            fn decode_le_bytes(src: &[u8]) -> Self {
                let mut arr = [0u8; core::mem::size_of::<$ty>()];
                arr.copy_from_slice(&src[..core::mem::size_of::<$ty>()]);
                <$ty>::from_le_bytes(arr)
            }
        }
    };
}

impl_prim_int_scalar!(u8, ScalarDType::U8);
impl_prim_int_scalar!(i8, ScalarDType::I8);
impl_prim_int_scalar!(u16, ScalarDType::U16);
impl_prim_int_scalar!(i16, ScalarDType::I16);
impl_prim_int_scalar!(u32, ScalarDType::U32);
impl_prim_int_scalar!(i32, ScalarDType::I32);
impl_prim_int_scalar!(u64, ScalarDType::U64);
impl_prim_int_scalar!(i64, ScalarDType::I64);
impl_prim_int_scalar!(u128, ScalarDType::U128);
impl_prim_int_scalar!(i128, ScalarDType::I128);

impl ScalarElement for QInt8 {
    const DTYPE: ScalarDType = ScalarDType::QInt8;
    fn zero() -> Self { Self(0) }
    fn one() -> Self { Self(1) }
    fn to_f64_lossy(self) -> f64 { self.0 as f64 }
    fn from_f64_lossy(v: f64) -> Self { Self(v as i8) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[0] = self.0 as u8; }
    fn decode_le_bytes(src: &[u8]) -> Self { Self(src[0] as i8) }
}

impl ScalarElement for QUInt8 {
    const DTYPE: ScalarDType = ScalarDType::QUInt8;
    fn zero() -> Self { Self(0) }
    fn one() -> Self { Self(1) }
    fn to_f64_lossy(self) -> f64 { self.0 as f64 }
    fn from_f64_lossy(v: f64) -> Self { Self(v as u8) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[0] = self.0; }
    fn decode_le_bytes(src: &[u8]) -> Self { Self(src[0]) }
}

impl ScalarElement for QInt32 {
    const DTYPE: ScalarDType = ScalarDType::QInt32;
    fn zero() -> Self { Self(0) }
    fn one() -> Self { Self(1) }
    fn to_f64_lossy(self) -> f64 { self.0 as f64 }
    fn from_f64_lossy(v: f64) -> Self { Self(v as i32) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..4].copy_from_slice(&self.0.to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self {
        Self(i32::from_le_bytes([src[0], src[1], src[2], src[3]]))
    }
}

impl ScalarElement for F16 {
    const DTYPE: ScalarDType = ScalarDType::F16;
    fn zero() -> Self { F16::from_bits(0) }
    fn one() -> Self { F16::from_f32(1.0) }
    fn to_f64_lossy(self) -> f64 { self.to_f32() as f64 }
    fn from_f64_lossy(v: f64) -> Self { F16::from_f32(v as f32) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..2].copy_from_slice(&self.to_bits().to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self { F16::from_bits(u16::from_le_bytes([src[0], src[1]])) }
}

impl ScalarElement for BF16 {
    const DTYPE: ScalarDType = ScalarDType::BF16;
    fn zero() -> Self { BF16::from_bits(0) }
    fn one() -> Self { BF16::from_f32(1.0) }
    fn to_f64_lossy(self) -> f64 { self.to_f32() as f64 }
    fn from_f64_lossy(v: f64) -> Self { BF16::from_f32(v as f32) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..2].copy_from_slice(&self.to_bits().to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self { BF16::from_bits(u16::from_le_bytes([src[0], src[1]])) }
}

impl ScalarElement for TF32 {
    const DTYPE: ScalarDType = ScalarDType::TF32;
    fn zero() -> Self { TF32::from_bits(0) }
    fn one() -> Self { TF32::from_f32(1.0) }
    fn to_f64_lossy(self) -> f64 { self.to_f32() as f64 }
    fn from_f64_lossy(v: f64) -> Self { TF32::from_f32(v as f32) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..4].copy_from_slice(&self.to_bits().to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self {
        TF32::from_bits(u32::from_le_bytes([src[0], src[1], src[2], src[3]]))
    }
}

impl ScalarElement for f32 {
    const DTYPE: ScalarDType = ScalarDType::F32;
    fn zero() -> Self { 0.0 }
    fn one() -> Self { 1.0 }
    fn to_f64_lossy(self) -> f64 { self as f64 }
    fn from_f64_lossy(v: f64) -> Self { v as f32 }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..4].copy_from_slice(&self.to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self {
        f32::from_le_bytes([src[0], src[1], src[2], src[3]])
    }
}

impl ScalarElement for f64 {
    const DTYPE: ScalarDType = ScalarDType::F64;
    fn zero() -> Self { 0.0 }
    fn one() -> Self { 1.0 }
    fn to_f64_lossy(self) -> f64 { self }
    fn from_f64_lossy(v: f64) -> Self { v }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..8].copy_from_slice(&self.to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self {
        f64::from_le_bytes([src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]])
    }
}

impl ScalarElement for F128 {
    const DTYPE: ScalarDType = ScalarDType::F128;
    fn zero() -> Self { F128::ZERO }
    fn one() -> Self { F128::ONE }
    fn to_f64_lossy(self) -> f64 { self.to_f64() }
    fn from_f64_lossy(v: f64) -> Self { F128::from_f64(v) }
    fn encode_le_bytes(self, dst: &mut [u8]) { dst[..16].copy_from_slice(&self.0.to_le_bytes()); }
    fn decode_le_bytes(src: &[u8]) -> Self {
        let mut arr = [0u8; 16];
        arr.copy_from_slice(&src[..16]);
        F128(u128::from_le_bytes(arr))
    }
}

macro_rules! impl_fp8_scalar {
    ($ty:ty, $dt:expr) => {
        impl ScalarElement for $ty {
            const DTYPE: ScalarDType = $dt;
            fn zero() -> Self { <$ty>::from_f32(0.0) }
            fn one() -> Self { <$ty>::from_f32(1.0) }
            fn to_f64_lossy(self) -> f64 { self.to_f32() as f64 }
            fn from_f64_lossy(v: f64) -> Self { <$ty>::from_f32(v as f32) }
            fn encode_le_bytes(self, dst: &mut [u8]) { dst[0] = self.to_bits(); }
            fn decode_le_bytes(src: &[u8]) -> Self { <$ty>::from_bits(src[0]) }
        }
    };
}

impl_fp8_scalar!(F8E4M3FN, ScalarDType::F8E4M3FN);
impl_fp8_scalar!(F8E5M2, ScalarDType::F8E5M2);
impl_fp8_scalar!(F8E4M3FNUZ, ScalarDType::F8E4M3FNUZ);
impl_fp8_scalar!(F8E5M2FNUZ, ScalarDType::F8E5M2FNUZ);
impl_fp8_scalar!(F8E8M0FNU, ScalarDType::F8E8M0FNU);
impl_fp8_scalar!(F8E5M3FNU, ScalarDType::F8E5M3FNU);
impl_fp8_scalar!(F8E3M4, ScalarDType::F8E3M4);
impl_fp8_scalar!(F8E4M3, ScalarDType::F8E4M3);
impl_fp8_scalar!(F8E4M3B11FNUZ, ScalarDType::F8E4M3B11FNUZ);

impl ScalarElement for Complex32 {
    const DTYPE: ScalarDType = ScalarDType::C32;
    fn zero() -> Self { Self::from_f32(0.0, 0.0) }
    fn one() -> Self { Self::from_f32(1.0, 0.0) }
    fn to_f64_lossy(self) -> f64 { self.re.to_f32() as f64 }
    fn from_f64_lossy(v: f64) -> Self { Self::from_f32(v as f32, 0.0) }
    fn encode_le_bytes(self, dst: &mut [u8]) {
        dst[..2].copy_from_slice(&self.re.to_bits().to_le_bytes());
        dst[2..4].copy_from_slice(&self.im.to_bits().to_le_bytes());
    }
    fn decode_le_bytes(src: &[u8]) -> Self {
        Self {
            re: F16::from_bits(u16::from_le_bytes([src[0], src[1]])),
            im: F16::from_bits(u16::from_le_bytes([src[2], src[3]])),
        }
    }
}

impl ScalarElement for Complex64 {
    const DTYPE: ScalarDType = ScalarDType::C64;
    fn zero() -> Self { Complex64 { re: 0.0, im: 0.0 } }
    fn one() -> Self { Complex64 { re: 1.0, im: 0.0 } }
    fn to_f64_lossy(self) -> f64 { self.re as f64 }
    fn from_f64_lossy(v: f64) -> Self { Complex64 { re: v as f32, im: 0.0 } }
    fn encode_le_bytes(self, dst: &mut [u8]) {
        dst[..4].copy_from_slice(&self.re.to_le_bytes());
        dst[4..8].copy_from_slice(&self.im.to_le_bytes());
    }
    fn decode_le_bytes(src: &[u8]) -> Self {
        Complex64 {
            re: f32::from_le_bytes([src[0], src[1], src[2], src[3]]),
            im: f32::from_le_bytes([src[4], src[5], src[6], src[7]]),
        }
    }
}

impl ScalarElement for Complex128 {
    const DTYPE: ScalarDType = ScalarDType::C128;
    fn zero() -> Self { Complex128 { re: 0.0, im: 0.0 } }
    fn one() -> Self { Complex128 { re: 1.0, im: 0.0 } }
    fn to_f64_lossy(self) -> f64 { self.re }
    fn from_f64_lossy(v: f64) -> Self { Complex128 { re: v, im: 0.0 } }
    fn encode_le_bytes(self, dst: &mut [u8]) {
        dst[..8].copy_from_slice(&self.re.to_le_bytes());
        dst[8..16].copy_from_slice(&self.im.to_le_bytes());
    }
    fn decode_le_bytes(src: &[u8]) -> Self {
        Complex128 {
            re: f64::from_le_bytes([src[0], src[1], src[2], src[3], src[4], src[5], src[6], src[7]]),
            im: f64::from_le_bytes([src[8], src[9], src[10], src[11], src[12], src[13], src[14], src[15]]),
        }
    }
}

impl ScalarElement for Complex256 {
    const DTYPE: ScalarDType = ScalarDType::C256;
    fn zero() -> Self { Self::new(F128::ZERO, F128::ZERO) }
    fn one() -> Self { Self::new(F128::ONE, F128::ZERO) }
    fn to_f64_lossy(self) -> f64 { self.re.to_f64() }
    fn from_f64_lossy(v: f64) -> Self { Self::new(F128::from_f64(v), F128::ZERO) }
    fn encode_le_bytes(self, dst: &mut [u8]) {
        dst[..16].copy_from_slice(&self.re.0.to_le_bytes());
        dst[16..32].copy_from_slice(&self.im.0.to_le_bytes());
    }
    fn decode_le_bytes(src: &[u8]) -> Self {
        let mut r = [0u8; 16];
        let mut i = [0u8; 16];
        r.copy_from_slice(&src[..16]);
        i.copy_from_slice(&src[16..32]);
        Self::new(F128(u128::from_le_bytes(r)), F128(u128::from_le_bytes(i)))
    }
}

/// Reads element `i` of a packed little-endian dense byte buffer as `(re_f64, im_f64)`.
#[inline(never)]
pub fn read_dense_elem_c128(buf: &[u8], dt: ScalarDType, idx: usize) -> (f64, f64) {
    let bsz = dt.byte_size();
    let s = &buf[idx * bsz..(idx + 1) * bsz];
    match dt {
        ScalarDType::Bool => (bool::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::U8 => (u8::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::I8 => (i8::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::U16 => (u16::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::I16 => (i16::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::U32 => (u32::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::I32 => (i32::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::U64 => (u64::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::I64 => (i64::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::U128 => (u128::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::I128 => (i128::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::QInt8 => (QInt8::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::QUInt8 => (QUInt8::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::QInt32 => (QInt32::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F16 => (F16::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::BF16 => (BF16::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::TF32 => (TF32::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F32 => (f32::decode_le_bytes(s) as f64, 0.0),
        ScalarDType::F64 => (f64::decode_le_bytes(s), 0.0),
        ScalarDType::F128 => (F128::decode_le_bytes(s).to_f64(), 0.0),
        ScalarDType::F8E4M3FN => (F8E4M3FN::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E5M2 => (F8E5M2::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E4M3FNUZ => (F8E4M3FNUZ::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E5M2FNUZ => (F8E5M2FNUZ::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E8M0FNU => (F8E8M0FNU::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E5M3FNU => (F8E5M3FNU::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E3M4 => (F8E3M4::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E4M3 => (F8E4M3::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::F8E4M3B11FNUZ => (F8E4M3B11FNUZ::decode_le_bytes(s).to_f64_lossy(), 0.0),
        ScalarDType::BC32 => {
            let re = BF16::from_bits(u16::from_le_bytes([s[0], s[1]])).to_f32() as f64;
            let im = BF16::from_bits(u16::from_le_bytes([s[2], s[3]])).to_f32() as f64;
            (re, im)
        }
        ScalarDType::C32 => {
            let c = Complex32::decode_le_bytes(s);
            (c.re.to_f32() as f64, c.im.to_f32() as f64)
        }
        ScalarDType::C64 => {
            let c = Complex64::decode_le_bytes(s);
            (c.re as f64, c.im as f64)
        }
        ScalarDType::C128 => {
            let c = Complex128::decode_le_bytes(s);
            (c.re, c.im)
        }
        ScalarDType::C256 => {
            let c = Complex256::decode_le_bytes(s);
            (c.re.to_f64(), c.im.to_f64())
        }
    }
}

/// Writes `(re_f64, im_f64)` into element `i` of a packed little-endian dense byte buffer.
#[inline(never)]
pub fn write_dense_elem_c128(buf: &mut [u8], dt: ScalarDType, idx: usize, re: f64, im: f64) {
    let bsz = dt.byte_size();
    let d = &mut buf[idx * bsz..(idx + 1) * bsz];
    match dt {
        ScalarDType::Bool => bool::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::U8 => u8::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::I8 => i8::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::U16 => u16::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::I16 => i16::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::U32 => u32::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::I32 => i32::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::U64 => u64::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::I64 => i64::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::U128 => u128::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::I128 => i128::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::QInt8 => QInt8::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::QUInt8 => QUInt8::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::QInt32 => QInt32::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F16 => F16::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::BF16 => BF16::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::TF32 => TF32::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F32 => f32::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F64 => re.encode_le_bytes(d),
        ScalarDType::F128 => F128::from_f64(re).encode_le_bytes(d),
        ScalarDType::F8E4M3FN => F8E4M3FN::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E5M2 => F8E5M2::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E4M3FNUZ => F8E4M3FNUZ::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E5M2FNUZ => F8E5M2FNUZ::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E8M0FNU => F8E8M0FNU::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E5M3FNU => F8E5M3FNU::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E3M4 => F8E3M4::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E4M3 => F8E4M3::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::F8E4M3B11FNUZ => F8E4M3B11FNUZ::from_f64_lossy(re).encode_le_bytes(d),
        ScalarDType::BC32 => {
            let rb = BF16::from_f32(re as f32).to_bits().to_le_bytes();
            let ib = BF16::from_f32(im as f32).to_bits().to_le_bytes();
            d[0] = rb[0];
            d[1] = rb[1];
            d[2] = ib[0];
            d[3] = ib[1];
        }
        ScalarDType::C32 => Complex32::from_f32(re as f32, im as f32).encode_le_bytes(d),
        ScalarDType::C64 => Complex64 { re: re as f32, im: im as f32 }.encode_le_bytes(d),
        ScalarDType::C128 => Complex128 { re, im }.encode_le_bytes(d),
        ScalarDType::C256 => Complex256::new(F128::from_f64(re), F128::from_f64(im)).encode_le_bytes(d),
    }
}

/// Universal `#![no_std]` zero-unsafe cast across ALL 33×33 `ScalarDType` pairs.
pub fn cast_dense_bytes(
    src: &[u8],
    src_dt: ScalarDType,
    dst_dt: ScalarDType,
    dst: &mut [u8],
) -> Result<(), DTypeFormatError> {
    let s_bsz = src_dt.byte_size();
    let d_bsz = dst_dt.byte_size();
    if src.len() % s_bsz != 0 {
        return Err(DTypeFormatError::UnalignedSubByteCount {
            numel: src.len() as u64,
            align_elems: s_bsz as u64,
        });
    }
    let n = src.len() / s_bsz;
    if dst.len() < n * d_bsz {
        return Err(DTypeFormatError::ByteSizeOverflow { numel: n as u64 });
    }
    if src_dt == dst_dt {
        dst[..src.len()].copy_from_slice(src);
        return Ok(());
    }
    // Preserve exact 128-bit integer / F128 fidelity on direct wide paths
    if src_dt == ScalarDType::I128 && dst_dt == ScalarDType::F128 {
        for i in 0..n {
            let v = i128::decode_le_bytes(&src[i * 16..(i + 1) * 16]);
            F128::from_i128(v).encode_le_bytes(&mut dst[i * 16..(i + 1) * 16]);
        }
        return Ok(());
    }
    if src_dt == ScalarDType::U128 && dst_dt == ScalarDType::F128 {
        for i in 0..n {
            let v = u128::decode_le_bytes(&src[i * 16..(i + 1) * 16]);
            F128::from_u128(v).encode_le_bytes(&mut dst[i * 16..(i + 1) * 16]);
        }
        return Ok(());
    }
    for i in 0..n {
        let (re, im) = read_dense_elem_c128(src, src_dt, i);
        write_dense_elem_c128(dst, dst_dt, i, re, im);
    }
    Ok(())
}
