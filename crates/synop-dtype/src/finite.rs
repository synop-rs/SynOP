//! Type-level exclusion of `NaN`, `+Inf`, and `-Inf` (`FiniteF32`, `FiniteF64`, `NonFiniteError`).
//!
//! Designed for `#![no_std]` leaf safety: finite floats satisfy a sound mathematical total order
//! (`Eq` + `Ord`) and never silently propagate `NaN` or `Inf` across AI training/inference kernels.

use core::cmp::Ordering;
use core::fmt;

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
}
