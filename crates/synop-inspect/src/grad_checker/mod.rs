//! Higher-order numerical gradient, Jacobian, matrix-free adjoint (JVP/VJP),
//! Hessian symmetry, grad-of-grad (HVP), and bitwise determinism verifier.
//!
//! Provides `#![forbid(unsafe_code)]`, zero-external-dependency verification
//! primitives built on L0 deterministic [`synop_dtype::PhiloxRng`] probes:
//! - 1st-order forward, 2nd-order central, and 4th-order Richardson-extrapolated
//!   finite differences (`O(h)`, `O(h^2)`, `O(h^4)`) for scalar losses, vector
//!   Jacobians, and directional Hessian-vector products (`check_gradgrad`).
//! - Matrix-free `O(1)` adjoint consistency verification
//!   `<J v, u> == <v, J^T u>` and Hessian symmetry `<u, H v> == <v, H u>`.
//! - Bitwise (`f64::to_bits`) determinism, non-finite, and subnormal detection.
//! - Direct emission of structured findings into [`InspectReport`].

mod finite_diff;
mod probes;

#[cfg(test)]
mod tests;

use crate::session::{InspectError, InspectResult};

/// Finite-difference stencil order for numerical differentiation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum FiniteDiffMethod {
    /// 1st-order forward difference: `(f(x + h e_i) - f(x)) / h`, truncation error `O(h)`.
    Forward1st,
    /// 2nd-order central difference: `(f(x + h e_i) - f(x - h e_i)) / (2 h)`, truncation error `O(h^2)`.
    Central2nd,
    /// 4th-order Richardson extrapolation of central differences:
    /// `(-f(x + h e_i) + 8 f(x + (h/2) e_i) - 8 f(x - (h/2) e_i) + f(x - h e_i)) / (6 h)`,
    /// truncation error `O(h^4)`.
    #[default]
    Richardson4th,
}

impl FiniteDiffMethod {
    /// Recommended default step size `h` for this stencil in `f64` arithmetic.
    #[inline]
    pub const fn default_eps(self) -> f64 {
        match self {
            Self::Forward1st => 1e-6,
            Self::Central2nd => 1e-4,
            Self::Richardson4th => 1e-3,
        }
    }

    /// Formal truncation-error order of the stencil (`1`, `2`, or `4`).
    #[inline]
    pub const fn order(self) -> u32 {
        match self {
            Self::Forward1st => 1,
            Self::Central2nd => 2,
            Self::Richardson4th => 4,
        }
    }

    /// Human-readable method name for diagnostics.
    #[inline]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Forward1st => "Forward1st",
            Self::Central2nd => "Central2nd",
            Self::Richardson4th => "Richardson4th",
        }
    }
}

/// Configuration for [`GradientChecker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradCheckConfig {
    /// Finite-difference stencil method (default: [`FiniteDiffMethod::Richardson4th`]).
    pub method: FiniteDiffMethod,
    /// Step size `h` (default: `1e-4` for [`FiniteDiffMethod::Central2nd`], `1e-3` for [`FiniteDiffMethod::Richardson4th`]).
    pub eps: f64,
    /// Relative tolerance `rtol` in `|a - n| <= atol + rtol * |n|` (default: `1e-4`).
    pub rtol: f64,
    /// Absolute tolerance `atol` in `|a - n| <= atol + rtol * |n|` (default: `1e-5`).
    pub atol: f64,
    /// Number of deterministic [`PhiloxRng`] probe pairs for adjoint and Hessian symmetry checks (default: `16`).
    pub adjoint_probes: usize,
    /// Number of repeated evaluations for determinism and finiteness verification (default: `4`).
    pub determinism_trials: usize,
    /// Deterministic seed for [`PhiloxRng`] probe generation (default: `0x6AAD_C4EC`).
    pub seed: u64,
}

impl GradCheckConfig {
    /// Default deterministic probe seed.
    pub const DEFAULT_SEED: u64 = 0x6AAD_C4EC;

    /// Constructs a configuration using the recommended step size for `method`.
    #[inline]
    pub const fn for_method(method: FiniteDiffMethod) -> Self {
        Self {
            method,
            eps: method.default_eps(),
            rtol: 1e-4,
            atol: 1e-5,
            adjoint_probes: 16,
            determinism_trials: 4,
            seed: Self::DEFAULT_SEED,
        }
    }

    /// Validates all fields of the configuration.
    pub fn validate(&self) -> InspectResult<()> {
        self.validate_fd()?;
        self.validate_probes()?;
        self.validate_determinism()?;
        Ok(())
    }

    fn validate_tolerances(&self) -> InspectResult<()> {
        if !self.rtol.is_finite() || self.rtol < 0.0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::rtol must be finite and >= 0.0",
            ));
        }
        if !self.atol.is_finite() || self.atol < 0.0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::atol must be finite and >= 0.0",
            ));
        }
        Ok(())
    }

    fn validate_eps(&self) -> InspectResult<()> {
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::eps must be finite and > 0.0",
            ));
        }
        Ok(())
    }

    fn validate_fd(&self) -> InspectResult<()> {
        self.validate_eps()?;
        self.validate_tolerances()
    }

    fn validate_probes(&self) -> InspectResult<()> {
        self.validate_tolerances()?;
        if self.adjoint_probes == 0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::adjoint_probes must be > 0",
            ));
        }
        Ok(())
    }

    fn validate_determinism(&self) -> InspectResult<()> {
        if self.determinism_trials == 0 {
            return Err(InspectError::InvalidArgument(
                "GradCheckConfig::determinism_trials must be > 0",
            ));
        }
        Ok(())
    }
}

impl Default for GradCheckConfig {
    fn default() -> Self {
        Self::for_method(FiniteDiffMethod::Richardson4th)
    }
}

/// Summary report comparing analytic vs. numerical gradients, Jacobians, or HVPs.
#[derive(Debug, Clone)]
pub struct GradCheckReport {
    pub method: FiniteDiffMethod,
    pub num_elements: usize,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub mean_abs_err: f64,
    pub worst_index: usize,
    pub analytic_at_worst: f64,
    pub numeric_at_worst: f64,
    pub non_finite_count: usize,
    pub numeric_grad: Vec<f64>,
}

/// Summary report for matrix-free JVP/VJP adjoint consistency (`<J v, u> == <v, J^T u>`).
#[derive(Debug, Clone, Copy)]
pub struct AdjointCheckReport {
    pub num_probes: usize,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_probe: usize,
    pub jvp_dot_at_worst: f64,
    pub vjp_dot_at_worst: f64,
    pub non_finite_count: usize,
}

/// Summary report for Hessian symmetry (`<u, H v> == <v, H u>`).
#[derive(Debug, Clone, Copy)]
pub struct HessianSymmetryReport {
    pub num_probes: usize,
    pub passed: bool,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub worst_probe: usize,
    pub u_h_v_at_worst: f64,
    pub v_h_u_at_worst: f64,
}

/// Summary report for bitwise determinism, finiteness, and subnormal detection.
#[derive(Debug, Clone, Copy)]
pub struct DeterminismCheckReport {
    pub trials: usize,
    pub bitwise_deterministic: bool,
    pub max_drift: f64,
    pub non_finite_count: usize,
    pub subnormal_count: usize,
}

/// Numerical gradient, Jacobian, adjoint, Hessian, and determinism verifier.
#[derive(Debug, Clone, Copy)]
pub struct GradientChecker {
    config: GradCheckConfig,
}

impl Default for GradientChecker {
    fn default() -> Self {
        Self::new(GradCheckConfig::default())
    }
}
