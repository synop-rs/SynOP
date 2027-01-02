//! Type-level exclusion of `NaN`, `+Inf`, and `-Inf` across ALL `synop-dtype` data types
//! (`FiniteF32`, `FiniteF64`, `FiniteF16`, `FiniteBF16`, `FiniteTF32`, `FiniteF8*`,
//! `FiniteComplex*`, generic `FiniteScalar<T>` / `FiniteComplex<T>`, and zero-allocation
//! byte-level validators for all 33 `ScalarDType`s and all `StorageFormat`s / `QuantScheme`s).
//!
//! Designed for `#![no_std]` leaf safety: finite floats satisfy a sound mathematical total order
//! (`Eq` + `Ord`) and never silently propagate `NaN` or `Inf` across AI training/inference kernels.

use core::cmp::Ordering;
use core::fmt;

use crate::format::{CompactFloatSpec, ScalarDType, StorageFormat};
use crate::fp8::{
    F8E3M4, F8E4M3, F8E4M3B11FNUZ, F8E4M3FN, F8E4M3FNUZ, F8E5M2, F8E5M2FNUZ, F8E5M3FNU, F8E8M0FNU,
};
use crate::quant::QuantScheme;
use crate::scalar::{Complex128, Complex64, ComplexScalar, ScalarCodec, BF16, F16, TF32};
use crate::softfloat::GenericSoftFloatEngine;

/// Error returned when a floating-point value is `NaN`, `+Inf`, or `-Inf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum NonFiniteError {
    /// IEEE-754 quiet or signaling NaN.
    Nan,
    /// Positive infinity (`+inf`).
    PosInfinity,
    /// Negative infinity (`-inf`).
    NegInfinity,
}

impl NonFiniteError {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Nan => "NaN",
            Self::PosInfinity => "+Inf",
            Self::NegInfinity => "-Inf",
        }
    }

    #[inline]
    pub fn classify_f32(v: f32) -> Option<Self> {
        if v.is_finite() {
            None
        } else if v.is_nan() {
            Some(Self::Nan)
        } else if v.is_sign_positive() {
            Some(Self::PosInfinity)
        } else {
            Some(Self::NegInfinity)
        }
    }

    #[inline]
    pub fn classify_f64(v: f64) -> Option<Self> {
        if v.is_finite() {
            None
        } else if v.is_nan() {
            Some(Self::Nan)
        } else if v.is_sign_positive() {
            Some(Self::PosInfinity)
        } else {
            Some(Self::NegInfinity)
        }
    }

    /// Zero-allocation IEEE-754 binary16 (`F16`) non-finite classifier.
    #[inline]
    pub const fn classify_f16_bits(bits: u16) -> Option<Self> {
        if (bits & 0x7C00) != 0x7C00 {
            None
        } else if (bits & 0x03FF) != 0 {
            Some(Self::Nan)
        } else if (bits & 0x8000) == 0 {
            Some(Self::PosInfinity)
        } else {
            Some(Self::NegInfinity)
        }
    }

    /// Zero-allocation `BF16` non-finite classifier.
    #[inline]
    pub const fn classify_bf16_bits(bits: u16) -> Option<Self> {
        if (bits & 0x7F80) != 0x7F80 {
            None
        } else if (bits & 0x007F) != 0 {
            Some(Self::Nan)
        } else if (bits & 0x8000) == 0 {
            Some(Self::PosInfinity)
        } else {
            Some(Self::NegInfinity)
        }
    }

    /// Zero-allocation `TF32` non-finite classifier (high 19 bits of IEEE binary32).
    #[inline]
    pub const fn classify_tf32_bits(bits: u32) -> Option<Self> {
        if (bits & 0x7F80_0000) != 0x7F80_0000 {
            None
        } else if (bits & 0x007F_FFFF) != 0 {
            Some(Self::Nan)
        } else if (bits & 0x8000_0000) == 0 {
            Some(Self::PosInfinity)
        } else {
            Some(Self::NegInfinity)
        }
    }

    /// Zero-allocation IEEE-754 binary128 (`F128`) non-finite classifier.
    #[inline]
    pub const fn classify_f128_bits(bits: u128) -> Option<Self> {
        let exp = (bits >> 112) & 0x7FFF;
        if exp != 0x7FFF {
            None
        } else if (bits & ((1u128 << 112) - 1)) != 0 {
            Some(Self::Nan)
        } else if (bits >> 127) == 0 {
            Some(Self::PosInfinity)
        } else {
            Some(Self::NegInfinity)
        }
    }

    /// Zero-allocation non-finite classifier for all 9 FP8 formats.
    #[inline]
    pub const fn classify_fp8_bits(dtype: ScalarDType, bits: u8) -> Option<Self> {
        let abs = bits & 0x7F;
        match dtype {
            ScalarDType::F8E4M3FN => {
                if abs == 0x7F {
                    Some(Self::Nan)
                } else {
                    None
                }
            }
            ScalarDType::F8E5M2 => {
                if abs > 0x7C {
                    Some(Self::Nan)
                } else if bits == 0x7C {
                    Some(Self::PosInfinity)
                } else if bits == 0xFC {
                    Some(Self::NegInfinity)
                } else {
                    None
                }
            }
            ScalarDType::F8E3M4 => {
                if abs > 0x70 {
                    Some(Self::Nan)
                } else if bits == 0x70 {
                    Some(Self::PosInfinity)
                } else if bits == 0xF0 {
                    Some(Self::NegInfinity)
                } else {
                    None
                }
            }
            ScalarDType::F8E4M3 => {
                if abs > 0x78 {
                    Some(Self::Nan)
                } else if bits == 0x78 {
                    Some(Self::PosInfinity)
                } else if bits == 0xF8 {
                    Some(Self::NegInfinity)
                } else {
                    None
                }
            }
            ScalarDType::F8E4M3FNUZ | ScalarDType::F8E5M2FNUZ | ScalarDType::F8E4M3B11FNUZ => {
                if bits == 0x80 {
                    Some(Self::Nan)
                } else {
                    None
                }
            }
            ScalarDType::F8E8M0FNU | ScalarDType::F8E5M3FNU => {
                if bits == 0xFF {
                    Some(Self::Nan)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    /// Zero-allocation classifier for any `CompactFloatSpec` element (`CustomFloat` / `PackedSubByte`).
    #[inline]
    pub fn classify_custom_float_bits(spec: CompactFloatSpec, raw_bits: u32) -> Option<Self> {
        let fs = spec.unpack();
        if !fs.has_nan && !fs.has_inf {
            return None;
        }
        let f32_bits = GenericSoftFloatEngine::decode_validated_to_f32_bits(fs, raw_bits);
        Self::classify_f32(f32::from_bits(f32_bits))
    }

    /// Classifies one little-endian element slice of any of the 33 [`ScalarDType`] variants.
    #[inline]
    pub fn classify_scalar_le_bytes(dtype: ScalarDType, elem_bytes: &[u8]) -> Option<Self> {
        match dtype {
            ScalarDType::Bool
            | ScalarDType::U8
            | ScalarDType::I8
            | ScalarDType::U16
            | ScalarDType::I16
            | ScalarDType::U32
            | ScalarDType::I32
            | ScalarDType::U64
            | ScalarDType::I64
            | ScalarDType::U128
            | ScalarDType::I128
            | ScalarDType::QInt8
            | ScalarDType::QUInt8
            | ScalarDType::QInt32 => None,
            ScalarDType::F16 => {
                if elem_bytes.len() < 2 {
                    return None;
                }
                Self::classify_f16_bits(u16::from_le_bytes([elem_bytes[0], elem_bytes[1]]))
            }
            ScalarDType::BF16 => {
                if elem_bytes.len() < 2 {
                    return None;
                }
                Self::classify_bf16_bits(u16::from_le_bytes([elem_bytes[0], elem_bytes[1]]))
            }
            ScalarDType::TF32 => {
                if elem_bytes.len() < 4 {
                    return None;
                }
                Self::classify_tf32_bits(u32::from_le_bytes([
                    elem_bytes[0],
                    elem_bytes[1],
                    elem_bytes[2],
                    elem_bytes[3],
                ]))
            }
            ScalarDType::F32 => {
                if elem_bytes.len() < 4 {
                    return None;
                }
                Self::classify_f32(f32::from_le_bytes([
                    elem_bytes[0],
                    elem_bytes[1],
                    elem_bytes[2],
                    elem_bytes[3],
                ]))
            }
            ScalarDType::F64 => {
                if elem_bytes.len() < 8 {
                    return None;
                }
                Self::classify_f64(f64::from_le_bytes([
                    elem_bytes[0],
                    elem_bytes[1],
                    elem_bytes[2],
                    elem_bytes[3],
                    elem_bytes[4],
                    elem_bytes[5],
                    elem_bytes[6],
                    elem_bytes[7],
                ]))
            }
            ScalarDType::F128 => {
                if elem_bytes.len() < 16 {
                    return None;
                }
                let mut arr = [0u8; 16];
                arr.copy_from_slice(&elem_bytes[..16]);
                Self::classify_f128_bits(u128::from_le_bytes(arr))
            }
            ScalarDType::F8E4M3FN
            | ScalarDType::F8E5M2
            | ScalarDType::F8E4M3FNUZ
            | ScalarDType::F8E5M2FNUZ
            | ScalarDType::F8E8M0FNU
            | ScalarDType::F8E5M3FNU
            | ScalarDType::F8E3M4
            | ScalarDType::F8E4M3
            | ScalarDType::F8E4M3B11FNUZ => {
                if elem_bytes.is_empty() {
                    return None;
                }
                Self::classify_fp8_bits(dtype, elem_bytes[0])
            }
            ScalarDType::BC32 => {
                if elem_bytes.len() < 4 {
                    return None;
                }
                Self::classify_bf16_bits(u16::from_le_bytes([elem_bytes[0], elem_bytes[1]]))
                    .or_else(|| {
                        Self::classify_bf16_bits(u16::from_le_bytes([elem_bytes[2], elem_bytes[3]]))
                    })
            }
            ScalarDType::C32 => {
                if elem_bytes.len() < 4 {
                    return None;
                }
                Self::classify_f16_bits(u16::from_le_bytes([elem_bytes[0], elem_bytes[1]]))
                    .or_else(|| {
                        Self::classify_f16_bits(u16::from_le_bytes([elem_bytes[2], elem_bytes[3]]))
                    })
            }
            ScalarDType::C64 => {
                if elem_bytes.len() < 8 {
                    return None;
                }
                Self::classify_scalar_le_bytes(ScalarDType::F32, &elem_bytes[0..4])
                    .or_else(|| Self::classify_scalar_le_bytes(ScalarDType::F32, &elem_bytes[4..8]))
            }
            ScalarDType::C128 => {
                if elem_bytes.len() < 16 {
                    return None;
                }
                Self::classify_scalar_le_bytes(ScalarDType::F64, &elem_bytes[0..8]).or_else(|| {
                    Self::classify_scalar_le_bytes(ScalarDType::F64, &elem_bytes[8..16])
                })
            }
            ScalarDType::C256 => {
                if elem_bytes.len() < 32 {
                    return None;
                }
                Self::classify_scalar_le_bytes(ScalarDType::F128, &elem_bytes[0..16]).or_else(
                    || Self::classify_scalar_le_bytes(ScalarDType::F128, &elem_bytes[16..32]),
                )
            }
        }
    }
}

impl fmt::Display for NonFiniteError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Guaranteed-finite `f32` (`!is_nan() && !is_infinite()`).
///
/// Layout is identical to `f32` (`#[repr(transparent)]`, 4 bytes).
/// Implements `Eq` and `Ord` soundly via IEEE-754 `total_cmp` (with `-0.0` normalized to `+0.0`
/// on construction so `0.0 == -0.0` and `Ord`/`Eq`/`Hash` stay strictly consistent).
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct FiniteF32(f32);

impl FiniteF32 {
    pub const ZERO: Self = Self(0.0);
    pub const ONE: Self = Self(1.0);

    #[inline]
    pub fn try_new(v: f32) -> Result<Self, NonFiniteError> {
        if let Some(err) = NonFiniteError::classify_f32(v) {
            return Err(err);
        }
        // Normalize -0.0 -> +0.0 so Eq/Ord/Hash are canonical.
        Ok(Self(if v == 0.0 { 0.0 } else { v }))
    }

    #[inline]
    pub const fn get(self) -> f32 {
        self.0
    }

    #[inline]
    pub fn checked_add(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 + rhs.0)
    }

    #[inline]
    pub fn checked_sub(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 - rhs.0)
    }

    #[inline]
    pub fn checked_mul(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 * rhs.0)
    }

    #[inline]
    pub fn checked_div(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 / rhs.0)
    }
}

impl PartialEq for FiniteF32 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for FiniteF32 {}

impl PartialOrd for FiniteF32 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FiniteF32 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl core::hash::Hash for FiniteF32 {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for FiniteF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Guaranteed-finite `f64` (`!is_nan() && !is_infinite()`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct FiniteF64(f64);

impl FiniteF64 {
    pub const ZERO: Self = Self(0.0);
    pub const ONE: Self = Self(1.0);

    #[inline]
    pub fn try_new(v: f64) -> Result<Self, NonFiniteError> {
        if let Some(err) = NonFiniteError::classify_f64(v) {
            return Err(err);
        }
        Ok(Self(if v == 0.0 { 0.0 } else { v }))
    }

    #[inline]
    pub const fn get(self) -> f64 {
        self.0
    }

    #[inline]
    pub fn checked_add(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 + rhs.0)
    }

    #[inline]
    pub fn checked_sub(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 - rhs.0)
    }

    #[inline]
    pub fn checked_mul(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 * rhs.0)
    }

    #[inline]
    pub fn checked_div(self, rhs: Self) -> Result<Self, NonFiniteError> {
        Self::try_new(self.0 / rhs.0)
    }
}

impl PartialEq for FiniteF64 {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl Eq for FiniteF64 {}

impl PartialOrd for FiniteF64 {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for FiniteF64 {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.total_cmp(&other.0)
    }
}

impl core::hash::Hash for FiniteF64 {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

impl fmt::Display for FiniteF64 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Validates that every element in `data` is finite (`!NaN && !Inf`).
/// Returns the first offending `(index, NonFiniteError)` on failure.
#[inline]
pub fn validate_slice_f32(data: &[f32]) -> Result<(), (usize, NonFiniteError)> {
    for (idx, &v) in data.iter().enumerate() {
        if let Some(err) = NonFiniteError::classify_f32(v) {
            return Err((idx, err));
        }
    }
    Ok(())
}

/// Validates that every element in `data` is finite (`!NaN && !Inf`).
/// Returns the first offending `(index, NonFiniteError)` on failure.
#[inline]
pub fn validate_slice_f64(data: &[f64]) -> Result<(), (usize, NonFiniteError)> {
    for (idx, &v) in data.iter().enumerate() {
        if let Some(err) = NonFiniteError::classify_f64(v) {
            return Err((idx, err));
        }
    }
    Ok(())
}

/// Error returned when constructing a domain-constrained finite scalar
/// (`PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum DomainScalarError {
    /// Value was `NaN`, `+Inf`, or `-Inf`.
    NonFinite(NonFiniteError),
    /// Value was finite but violated the domain predicate (e.g., `eps <= 0.0`).
    OutOfDomain(&'static str),
}

impl From<NonFiniteError> for DomainScalarError {
    #[inline]
    fn from(e: NonFiniteError) -> Self {
        Self::NonFinite(e)
    }
}

impl fmt::Display for DomainScalarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NonFinite(e) => write!(f, "non-finite scalar: {e}"),
            Self::OutOfDomain(msg) => write!(f, "scalar out of domain: {msg}"),
        }
    }
}

/// Strictly positive finite `f32` (`v > 0.0 && v.is_finite()`).
///
/// Designed for `eps` (RMSNorm/LayerNorm/Adam), sampling `temperature`, and `std_dev`:
/// makes division-by-zero (`1 / sqrt(var + eps)` or `logits / temperature`) impossible by type.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PositiveF32(FiniteF32);

impl PositiveF32 {
    /// Typical normalization epsilon (`1e-5`).
    pub const EPS_1E5: Self = Self(FiniteF32(1e-5));
    /// Typical Adam epsilon (`1e-8`).
    pub const EPS_1E8: Self = Self(FiniteF32(1e-8));
    pub const ONE: Self = Self(FiniteF32::ONE);

    #[inline]
    pub fn try_new(v: f32) -> Result<Self, DomainScalarError> {
        let fin = FiniteF32::try_new(v)?;
        if fin.get() > 0.0 {
            Ok(Self(fin))
        } else {
            Err(DomainScalarError::OutOfDomain("expected finite value > 0.0"))
        }
    }

    #[inline]
    pub const fn as_finite(self) -> FiniteF32 {
        self.0
    }

    #[inline]
    pub const fn get(self) -> f32 {
        self.0.get()
    }
}

impl fmt::Display for PositiveF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Non-negative finite `f32` (`v >= 0.0 && v.is_finite()`).
///
/// Designed for learning rates, weight decay, clip norms, and loss weights.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct NonNegativeF32(FiniteF32);

impl NonNegativeF32 {
    pub const ZERO: Self = Self(FiniteF32::ZERO);
    pub const ONE: Self = Self(FiniteF32::ONE);

    #[inline]
    pub fn try_new(v: f32) -> Result<Self, DomainScalarError> {
        let fin = FiniteF32::try_new(v)?;
        if fin.get() >= 0.0 {
            Ok(Self(fin))
        } else {
            Err(DomainScalarError::OutOfDomain(
                "expected finite value >= 0.0",
            ))
        }
    }

    #[inline]
    pub const fn as_finite(self) -> FiniteF32 {
        self.0
    }

    #[inline]
    pub const fn get(self) -> f32 {
        self.0.get()
    }
}

impl fmt::Display for NonNegativeF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Unit-interval finite `f32` (`0.0 <= v <= 1.0`).
///
/// Designed for probabilities, `dropout_p`, `top_p`, `beta1`/`beta2`, `gamma`, and `gae_lambda`.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct UnitIntervalF32(FiniteF32);

impl UnitIntervalF32 {
    pub const ZERO: Self = Self(FiniteF32::ZERO);
    pub const ONE: Self = Self(FiniteF32::ONE);

    #[inline]
    pub fn try_new(v: f32) -> Result<Self, DomainScalarError> {
        let fin = FiniteF32::try_new(v)?;
        let x = fin.get();
        if (0.0..=1.0).contains(&x) {
            Ok(Self(fin))
        } else {
            Err(DomainScalarError::OutOfDomain(
                "expected finite value in [0.0, 1.0]",
            ))
        }
    }

    #[inline]
    pub const fn as_finite(self) -> FiniteF32 {
        self.0
    }

    #[inline]
    pub const fn get(self) -> f32 {
        self.0.get()
    }

    /// Returns `1.0 - self` (guaranteed still in `[0.0, 1.0]`).
    #[inline]
    pub fn complement(self) -> Self {
        let c = (1.0 - self.0.get()).clamp(0.0, 1.0);
        Self(FiniteF32(if c == 0.0 { 0.0 } else { c }))
    }
}

impl fmt::Display for UnitIntervalF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Finite log-probability `f32` (`v <= 0.0 && v.is_finite()`).
///
/// Designed for RL policy/reference log-probabilities so corrupted positive log-probs (`p > 1`)
/// or `NaN`/`±Inf` are rejected at construction.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct LogProbF32(FiniteF32);

impl LogProbF32 {
    pub const ZERO: Self = Self(FiniteF32::ZERO);

    #[inline]
    pub fn try_new(v: f32) -> Result<Self, DomainScalarError> {
        let fin = FiniteF32::try_new(v)?;
        if fin.get() <= 0.0 {
            Ok(Self(fin))
        } else {
            Err(DomainScalarError::OutOfDomain(
                "expected finite log-probability <= 0.0",
            ))
        }
    }

    #[inline]
    pub const fn as_finite(self) -> FiniteF32 {
        self.0
    }

    #[inline]
    pub const fn get(self) -> f32 {
        self.0.get()
    }
}

impl fmt::Display for LogProbF32 {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.0)
    }
}

/// Generic guaranteed-finite wrapper for ANY real [`ScalarCodec`] type
/// (`F16`, `BF16`, `TF32`, `f32`, `f64`, all 9 `F8*` variants, and integers).
///
/// Layout is identical to `T` (`#[repr(transparent)]`, zero runtime overhead).
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct FiniteScalar<T: ScalarCodec>(T);

impl<T: ScalarCodec> FiniteScalar<T> {
    #[inline]
    pub fn try_new(v: T) -> Result<Self, NonFiniteError> {
        if v.is_nan() {
            return Err(NonFiniteError::Nan);
        }
        if v.is_infinite() {
            return Err(if v.to_f32().is_sign_positive() {
                NonFiniteError::PosInfinity
            } else {
                NonFiniteError::NegInfinity
            });
        }
        let val = if v.to_f32() == 0.0 {
            T::from_f32(0.0)
        } else {
            v
        };
        Ok(Self(val))
    }

    #[inline]
    pub const fn get(self) -> T {
        self.0
    }

    #[inline]
    pub fn to_f32(self) -> f32 {
        self.0.to_f32()
    }

    #[inline]
    pub fn to_f64(self) -> f64 {
        self.0.to_f64()
    }
}

impl<T: ScalarCodec> PartialEq for FiniteScalar<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl<T: ScalarCodec> Eq for FiniteScalar<T> {}

impl<T: ScalarCodec> PartialOrd for FiniteScalar<T> {
    #[inline]
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl<T: ScalarCodec> Ord for FiniteScalar<T> {
    #[inline]
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.to_f64().total_cmp(&other.0.to_f64())
    }
}

impl<T: ScalarCodec> core::hash::Hash for FiniteScalar<T> {
    #[inline]
    fn hash<H: core::hash::Hasher>(&self, state: &mut H) {
        self.0.to_bits().hash(state);
    }
}

/// Generic guaranteed-finite wrapper for ANY [`ComplexScalar`] type
/// (`Complex32`, `Complex64`, `Complex128`, `Complex256`).
#[repr(transparent)]
#[derive(Clone, Copy, Debug)]
pub struct FiniteComplex<T: ComplexScalar>(T);

impl<T: ComplexScalar> FiniteComplex<T> {
    #[inline]
    pub fn try_new(v: T) -> Result<Self, NonFiniteError> {
        if let Some(err) = NonFiniteError::classify_f64(v.re().to_f64())
            .or_else(|| NonFiniteError::classify_f64(v.im().to_f64()))
        {
            return Err(err);
        }
        Ok(Self(v))
    }

    #[inline]
    pub const fn get(self) -> T {
        self.0
    }
}

impl<T: ComplexScalar> PartialEq for FiniteComplex<T> {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}

impl<T: ComplexScalar> Eq for FiniteComplex<T> {}

/// Guaranteed-finite IEEE-754 binary16 (`F16`, 2 bytes).
pub type FiniteF16 = FiniteScalar<F16>;
/// Guaranteed-finite Brain Float 16 (`BF16`, 2 bytes).
pub type FiniteBF16 = FiniteScalar<BF16>;
/// Guaranteed-finite TensorFloat-32 (`TF32`, 4 bytes).
pub type FiniteTF32 = FiniteScalar<TF32>;
/// Guaranteed-finite FP8 E4M3FN (`F8E4M3FN`, 1 byte).
pub type FiniteF8E4M3FN = FiniteScalar<F8E4M3FN>;
/// Guaranteed-finite FP8 E5M2 (`F8E5M2`, 1 byte).
pub type FiniteF8E5M2 = FiniteScalar<F8E5M2>;
/// Guaranteed-finite FP8 E4M3FNUZ (`F8E4M3FNUZ`, 1 byte).
pub type FiniteF8E4M3FNUZ = FiniteScalar<F8E4M3FNUZ>;
/// Guaranteed-finite FP8 E5M2FNUZ (`F8E5M2FNUZ`, 1 byte).
pub type FiniteF8E5M2FNUZ = FiniteScalar<F8E5M2FNUZ>;
/// Guaranteed-finite FP8 E8M0FNU microscaling exponent (`F8E8M0FNU`, 1 byte).
pub type FiniteF8E8M0FNU = FiniteScalar<F8E8M0FNU>;
/// Guaranteed-finite FP8 E5M3FNU (`F8E5M3FNU`, 1 byte).
pub type FiniteF8E5M3FNU = FiniteScalar<F8E5M3FNU>;
/// Guaranteed-finite FP8 E3M4 (`F8E3M4`, 1 byte).
pub type FiniteF8E3M4 = FiniteScalar<F8E3M4>;
/// Guaranteed-finite FP8 E4M3 (`F8E4M3`, 1 byte).
pub type FiniteF8E4M3 = FiniteScalar<F8E4M3>;
/// Guaranteed-finite FP8 E4M3B11FNUZ (`F8E4M3B11FNUZ`, 1 byte).
pub type FiniteF8E4M3B11FNUZ = FiniteScalar<F8E4M3B11FNUZ>;
/// Guaranteed-finite Complex64 (`2 × f32`, 8 bytes).
pub type FiniteComplex64 = FiniteComplex<Complex64>;
/// Guaranteed-finite Complex128 (`2 × f64`, 16 bytes).
pub type FiniteComplex128 = FiniteComplex<Complex128>;

/// Validates every element of a contiguous little-endian dense byte buffer for ANY of the 33
/// [`ScalarDType`]s with zero heap allocation. Returns the first `(elem_index, NonFiniteError)`.
pub fn validate_dense_bytes(
    dtype: ScalarDType,
    bytes: &[u8],
    numel: usize,
) -> Result<(), (usize, NonFiniteError)> {
    // Integer / bool / quantized-integer dtypes are always strictly finite in O(1).
    if matches!(
        dtype,
        ScalarDType::Bool
            | ScalarDType::U8
            | ScalarDType::I8
            | ScalarDType::U16
            | ScalarDType::I16
            | ScalarDType::U32
            | ScalarDType::I32
            | ScalarDType::U64
            | ScalarDType::I64
            | ScalarDType::U128
            | ScalarDType::I128
            | ScalarDType::QInt8
            | ScalarDType::QUInt8
            | ScalarDType::QInt32
    ) {
        return Ok(());
    }
    let elem_bytes = dtype.byte_size();
    let count = numel.min(bytes.len() / elem_bytes);
    for idx in 0..count {
        let off = idx * elem_bytes;
        if let Some(err) =
            NonFiniteError::classify_scalar_le_bytes(dtype, &bytes[off..off + elem_bytes])
        {
            return Err((idx, err));
        }
    }
    Ok(())
}

/// Validates that a contiguous dense byte buffer of ANY [`ScalarDType`] has no `NaN` and no `+Inf`
/// while permitting `-Inf` (for causal/padding attention masks).
pub fn validate_mask_safe_dense_bytes(
    dtype: ScalarDType,
    bytes: &[u8],
    numel: usize,
) -> Result<(), (usize, NonFiniteError)> {
    if matches!(
        dtype,
        ScalarDType::Bool
            | ScalarDType::U8
            | ScalarDType::I8
            | ScalarDType::U16
            | ScalarDType::I16
            | ScalarDType::U32
            | ScalarDType::I32
            | ScalarDType::U64
            | ScalarDType::I64
            | ScalarDType::U128
            | ScalarDType::I128
            | ScalarDType::QInt8
            | ScalarDType::QUInt8
            | ScalarDType::QInt32
    ) {
        return Ok(());
    }
    let elem_bytes = dtype.byte_size();
    let count = numel.min(bytes.len() / elem_bytes);
    for idx in 0..count {
        let off = idx * elem_bytes;
        if let Some(err) =
            NonFiniteError::classify_scalar_le_bytes(dtype, &bytes[off..off + elem_bytes])
        {
            if err != NonFiniteError::NegInfinity {
                return Err((idx, err));
            }
        }
    }
    Ok(())
}

/// Validates every element/block scale of ANY [`StorageFormat`] buffer with zero heap allocation:
/// - `Dense(dt)`: all 33 scalar/float/FP8/complex types.
/// - `BitPacked1`: trivially always finite.
/// - `CustomFloat(spec)` / `PackedSubByte(spec)`: checks every bit-packed element against `FloatSpec`.
/// - `BlockQuantized(scheme)`: validates all embedded inline `F16` scales (all 13 GGUF schemes)
///   and FP8 payloads (`Mxfp8E4M3` / `Mxfp8E5M2`); integer-nibble payloads (`Mxfp4`, `Nvfp4`,
///   `Mxfp6`, `Nf4`, `Awq`, `Gptq`, `BitNet158`, `BnbFp4`, `Hqq`) carry no NaN/Inf bit patterns
///   (their companion scale tensors are validated as `Dense(F8E8M0FNU/F8E4M3FN/F16/F32)`).
pub fn validate_storage_bytes(
    format: StorageFormat,
    bytes: &[u8],
    numel: usize,
) -> Result<(), (usize, NonFiniteError)> {
    match format {
        StorageFormat::Dense(dt) => validate_dense_bytes(dt, bytes, numel),
        StorageFormat::BitPacked1 | StorageFormat::CustomQuant(_) => Ok(()),
        StorageFormat::CustomFloat(spec) => {
            let fs = spec.unpack();
            if !fs.has_nan && !fs.has_inf {
                return Ok(());
            }
            let bpe = (spec.total_bits() as usize).div_ceil(8);
            let count = numel.min(bytes.len() / bpe.max(1));
            for idx in 0..count {
                let off = idx * bpe;
                let mut raw = 0u32;
                for b in 0..bpe.min(4) {
                    raw |= (bytes[off + b] as u32) << (b * 8);
                }
                if let Some(err) = NonFiniteError::classify_custom_float_bits(spec, raw) {
                    return Err((idx, err));
                }
            }
            Ok(())
        }
        StorageFormat::PackedSubByte(spec) => {
            let fs = spec.unpack();
            if !fs.has_nan && !fs.has_inf {
                return Ok(());
            }
            let bits = spec.total_bits() as usize;
            let mask = if bits >= 32 { u32::MAX } else { (1u32 << bits) - 1 };
            let total_avail = (bytes.len() * 8) / bits.max(1);
            let count = numel.min(total_avail);
            for idx in 0..count {
                let bit_off = idx * bits;
                let byte_idx = bit_off / 8;
                let bit_shift = bit_off % 8;
                let mut chunk = 0u32;
                for b in 0..4 {
                    if byte_idx + b < bytes.len() {
                        chunk |= (bytes[byte_idx + b] as u32) << (b * 8);
                    }
                }
                let raw = (chunk >> bit_shift) & mask;
                if let Some(err) = NonFiniteError::classify_custom_float_bits(spec, raw) {
                    return Err((idx, err));
                }
            }
            Ok(())
        }
        StorageFormat::BlockQuantized(scheme) => {
            let spec = scheme.block_spec();
            let blk_bytes = spec.data_block_bytes as usize;
            if blk_bytes == 0 {
                return Ok(());
            }
            let num_blocks = bytes.len() / blk_bytes;
            match scheme {
                // Inline single F16 scale at byte offset [0..2]
                QuantScheme::GgufQ4_0
                | QuantScheme::GgufQ8_0
                | QuantScheme::GgufIq4Nl
                | QuantScheme::GgufIq2Xxs
                | QuantScheme::GgufIq4Xs
                | QuantScheme::GgufIq3Xxs
                | QuantScheme::GgufIq1S => {
                    for b in 0..num_blocks {
                        let off = b * blk_bytes;
                        if let Some(err) = NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                        ])) {
                            return Err((b, err));
                        }
                    }
                }
                // Inline dual F16 scales (d, dmin/m) at [0..2] and [2..4]
                QuantScheme::GgufQ4_1 | QuantScheme::GgufQ4_K | QuantScheme::GgufQ5_K => {
                    for b in 0..num_blocks {
                        let off = b * blk_bytes;
                        if let Some(err) = NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                            bytes[off],
                            bytes[off + 1],
                        ]))
                        .or_else(|| {
                            NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                                bytes[off + 2],
                                bytes[off + 3],
                            ]))
                        }) {
                            return Err((b, err));
                        }
                    }
                }
                // Q2_K (84B): dual F16 scales at [80..82] and [82..84]
                QuantScheme::GgufQ2_K => {
                    for b in 0..num_blocks {
                        let off = b * blk_bytes;
                        if let Some(err) = NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                            bytes[off + 80],
                            bytes[off + 81],
                        ]))
                        .or_else(|| {
                            NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                                bytes[off + 82],
                                bytes[off + 83],
                            ]))
                        }) {
                            return Err((b, err));
                        }
                    }
                }
                // Q3_K (110B): F16 scale at [108..110]
                QuantScheme::GgufQ3_K => {
                    for b in 0..num_blocks {
                        let off = b * blk_bytes;
                        if let Some(err) = NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                            bytes[off + 108],
                            bytes[off + 109],
                        ])) {
                            return Err((b, err));
                        }
                    }
                }
                // Q6_K (210B): F16 scale at [208..210]
                QuantScheme::GgufQ6_K => {
                    for b in 0..num_blocks {
                        let off = b * blk_bytes;
                        if let Some(err) = NonFiniteError::classify_f16_bits(u16::from_le_bytes([
                            bytes[off + 208],
                            bytes[off + 209],
                        ])) {
                            return Err((b, err));
                        }
                    }
                }
                // MXFP8 payloads contain raw FP8 elements (each can encode NaN/Inf)
                QuantScheme::Mxfp8E4M3 => {
                    return validate_dense_bytes(ScalarDType::F8E4M3FN, bytes, numel);
                }
                QuantScheme::Mxfp8E5M2 => {
                    return validate_dense_bytes(ScalarDType::F8E5M2, bytes, numel);
                }
                // Pure integer / nibble / finite-only FP4-FP6 payloads (no NaN/Inf encodings)
                QuantScheme::Mxfp4E2M1
                | QuantScheme::Nvfp4E2M1
                | QuantScheme::Mxfp6E2M3
                | QuantScheme::Mxfp6E3M2
                | QuantScheme::Nf4
                | QuantScheme::AwqInt4
                | QuantScheme::GptqInt4
                | QuantScheme::BitNet158
                | QuantScheme::BnbFp4
                | QuantScheme::HqqInt4
                | QuantScheme::HqqInt2 => {}
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_f32_rejects_nan_and_inf_and_orders_totally() {
        assert_eq!(FiniteF32::try_new(f32::NAN), Err(NonFiniteError::Nan));
        assert_eq!(
            FiniteF32::try_new(f32::INFINITY),
            Err(NonFiniteError::PosInfinity)
        );
        assert_eq!(
            FiniteF32::try_new(f32::NEG_INFINITY),
            Err(NonFiniteError::NegInfinity)
        );
        let a = FiniteF32::try_new(-0.0).unwrap();
        let b = FiniteF32::try_new(0.0).unwrap();
        assert_eq!(a, b);
        assert_eq!(a.cmp(&b), Ordering::Equal);
        assert_eq!(
            FiniteF32::ONE.checked_div(FiniteF32::ZERO),
            Err(NonFiniteError::PosInfinity)
        );
        assert_eq!(
            FiniteF32::ZERO.checked_div(FiniteF32::ZERO),
            Err(NonFiniteError::Nan)
        );
        assert_eq!(
            validate_slice_f32(&[1.0, 2.0, f32::NAN, 4.0]),
            Err((2, NonFiniteError::Nan))
        );
    }

    #[test]
    fn domain_scalars_enforce_bounds_and_zero_cost_layout() {
        assert_eq!(core::mem::size_of::<PositiveF32>(), 4);
        assert_eq!(core::mem::size_of::<NonNegativeF32>(), 4);
        assert_eq!(core::mem::size_of::<UnitIntervalF32>(), 4);
        assert_eq!(core::mem::size_of::<LogProbF32>(), 4);

        assert!(PositiveF32::try_new(1e-5).is_ok());
        assert!(PositiveF32::try_new(0.0).is_err());
        assert!(PositiveF32::try_new(-1.0).is_err());
        assert!(PositiveF32::try_new(f32::INFINITY).is_err());

        assert!(NonNegativeF32::try_new(0.0).is_ok());
        assert!(NonNegativeF32::try_new(-0.0).is_ok());
        assert!(NonNegativeF32::try_new(-1e-6).is_err());

        let u = UnitIntervalF32::try_new(0.25).unwrap();
        assert!((u.complement().get() - 0.75).abs() < 1e-6);
        assert!(UnitIntervalF32::try_new(-0.01).is_err());
        assert!(UnitIntervalF32::try_new(1.01).is_err());
        assert!(UnitIntervalF32::try_new(f32::NAN).is_err());

        assert!(LogProbF32::try_new(-0.693).is_ok());
        assert!(LogProbF32::try_new(0.0).is_ok());
        assert!(LogProbF32::try_new(0.001).is_err());
        assert!(LogProbF32::try_new(f32::NEG_INFINITY).is_err());
    }

    #[test]
    fn finite_newtypes_and_validators_cover_all_33_dtypes_and_quant_formats() {
        // 1. Concrete low-precision & complex Finite* newtypes (zero overhead layout)
        assert_eq!(core::mem::size_of::<FiniteF16>(), 2);
        assert_eq!(core::mem::size_of::<FiniteBF16>(), 2);
        assert_eq!(core::mem::size_of::<FiniteTF32>(), 4);
        assert_eq!(core::mem::size_of::<FiniteF8E4M3FN>(), 1);
        assert_eq!(core::mem::size_of::<FiniteF8E5M2>(), 1);
        assert_eq!(core::mem::size_of::<FiniteComplex64>(), 8);
        assert_eq!(core::mem::size_of::<FiniteComplex128>(), 16);

        assert!(FiniteBF16::try_new(BF16::from_f32(1.5)).is_ok());
        assert_eq!(FiniteBF16::try_new(BF16::NAN), Err(NonFiniteError::Nan));
        assert_eq!(FiniteBF16::try_new(BF16::INFINITY), Err(NonFiniteError::PosInfinity));
        assert_eq!(FiniteBF16::try_new(BF16::NEG_INFINITY), Err(NonFiniteError::NegInfinity));

        assert!(FiniteF16::try_new(F16::from_f32(1.5)).is_ok());
        assert_eq!(FiniteF16::try_new(F16::NAN), Err(NonFiniteError::Nan));
        assert_eq!(FiniteF16::try_new(F16::INFINITY), Err(NonFiniteError::PosInfinity));
        assert_eq!(FiniteF16::try_new(F16::NEG_INFINITY), Err(NonFiniteError::NegInfinity));

        assert_eq!(FiniteF8E4M3FN::try_new(F8E4M3FN::from_bits(0x7F)), Err(NonFiniteError::Nan));
        assert_eq!(FiniteF8E4M3FN::try_new(F8E4M3FN::from_bits(0xFF)), Err(NonFiniteError::Nan));
        assert!(FiniteF8E4M3FN::try_new(F8E4M3FN::from_bits(0x7E)).is_ok());

        assert_eq!(FiniteF8E5M2::try_new(F8E5M2::from_bits(0x7C)), Err(NonFiniteError::PosInfinity));
        assert_eq!(FiniteF8E5M2::try_new(F8E5M2::from_bits(0xFC)), Err(NonFiniteError::NegInfinity));
        assert_eq!(FiniteF8E5M2::try_new(F8E5M2::from_bits(0x7E)), Err(NonFiniteError::Nan));
        assert!(FiniteF8E5M2::try_new(F8E5M2::from_bits(0x7B)).is_ok());

        assert_eq!(FiniteF8E4M3FNUZ::try_new(F8E4M3FNUZ::from_bits(0x80)), Err(NonFiniteError::Nan));
        assert_eq!(FiniteF8E8M0FNU::try_new(F8E8M0FNU::from_bits(0xFF)), Err(NonFiniteError::Nan));
        assert!(FiniteF8E8M0FNU::try_new(F8E8M0FNU::from_bits(0x7F)).is_ok());

        assert!(FiniteComplex64::try_new(Complex64::new(1.0, -2.0)).is_ok());
        assert_eq!(
            FiniteComplex64::try_new(Complex64::new(1.0, f32::NAN)),
            Err(NonFiniteError::Nan)
        );
        assert_eq!(
            FiniteComplex128::try_new(Complex128::new(f64::NEG_INFINITY, 0.0)),
            Err(NonFiniteError::NegInfinity)
        );

        // 2. Zero-allocation dense byte validator across BF16, F16, FP8, C64, F128
        let mut bf16_bytes = [0u8; 6];
        bf16_bytes[0..2].copy_from_slice(&BF16::from_f32(1.0).to_bits().to_le_bytes());
        bf16_bytes[2..4].copy_from_slice(&BF16::NEG_INFINITY.to_bits().to_le_bytes());
        bf16_bytes[4..6].copy_from_slice(&BF16::from_f32(-2.0).to_bits().to_le_bytes());
        assert_eq!(
            validate_dense_bytes(ScalarDType::BF16, &bf16_bytes, 3),
            Err((1, NonFiniteError::NegInfinity))
        );
        // MaskSafe allows -Inf in BF16!
        assert_eq!(
            validate_mask_safe_dense_bytes(ScalarDType::BF16, &bf16_bytes, 3),
            Ok(())
        );
        bf16_bytes[2..4].copy_from_slice(&BF16::NAN.to_bits().to_le_bytes());
        assert_eq!(
            validate_mask_safe_dense_bytes(ScalarDType::BF16, &bf16_bytes, 3),
            Err((1, NonFiniteError::Nan))
        );

        // All 9 FP8 NaN encodings caught by validate_dense_bytes
        for (dt, bad_byte) in [
            (ScalarDType::F8E4M3FN, 0x7Fu8),
            (ScalarDType::F8E5M2, 0x7Du8),
            (ScalarDType::F8E4M3FNUZ, 0x80u8),
            (ScalarDType::F8E5M2FNUZ, 0x80u8),
            (ScalarDType::F8E4M3B11FNUZ, 0x80u8),
            (ScalarDType::F8E8M0FNU, 0xFFu8),
            (ScalarDType::F8E5M3FNU, 0xFFu8),
            (ScalarDType::F8E3M4, 0x71u8),
            (ScalarDType::F8E4M3, 0x79u8),
        ] {
            let buf = [0x00u8, bad_byte, 0x00u8];
            assert_eq!(
                validate_dense_bytes(dt, &buf, 3),
                Err((1, NonFiniteError::Nan)),
                "FP8 {dt:?} failed to reject NaN 0x{bad_byte:02X}"
            );
        }

        // 3. BlockQuantized GGUF inline F16 scale & MXFP8 payload validation
        let mut q4_0_block = [0u8; 18];
        q4_0_block[0..2].copy_from_slice(&F16::ONE.to_bits().to_le_bytes());
        assert_eq!(
            validate_storage_bytes(StorageFormat::BlockQuantized(QuantScheme::GgufQ4_0), &q4_0_block, 32),
            Ok(())
        );
        q4_0_block[0..2].copy_from_slice(&F16::NAN.to_bits().to_le_bytes());
        assert_eq!(
            validate_storage_bytes(StorageFormat::BlockQuantized(QuantScheme::GgufQ4_0), &q4_0_block, 32),
            Err((0, NonFiniteError::Nan))
        );

        let mut q6_k_block = [0u8; 210];
        q6_k_block[208..210].copy_from_slice(&F16::INFINITY.to_bits().to_le_bytes());
        assert_eq!(
            validate_storage_bytes(StorageFormat::BlockQuantized(QuantScheme::GgufQ6_K), &q6_k_block, 256),
            Err((0, NonFiniteError::PosInfinity))
        );

        let mut mxfp8_block = [0u8; 32];
        mxfp8_block[17] = 0x7F;
        assert_eq!(
            validate_storage_bytes(StorageFormat::BlockQuantized(QuantScheme::Mxfp8E4M3), &mxfp8_block, 32),
            Err((17, NonFiniteError::Nan))
        );

        // Every ScalarDType's all-zero buffer validates finite cleanly
        let zeros = [0u8; 64];
        for &dt in ScalarDType::ALL {
            assert_eq!(validate_dense_bytes(dt, &zeros, 2), Ok(()));
        }
    }
}
