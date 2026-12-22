//! Jacobian Spectrum, Dynamical Isometry & Input-Output Sensitivity Lens (`JacobianLens`).
//!
//! Provides exact and matrix-free Jacobian spectral diagnostics with zero external dependencies
//! and `#![forbid(unsafe_code)]`:
//! - Exact Jacobian materialization via forward-mode JVP, reverse-mode VJP, or 2nd-order central FD.
//! - Machine-precision singular value extraction via pure-Rust `f64` cyclic Jacobi eigensolver on
//!   the smaller Gram matrix ($J^T J$ when `in_dim <= out_dim`, else $J J^T$).
//! - Matrix-free spectral analysis combining deterministic `PhiloxRng` Rademacher Hutchinson
//!   Frobenius estimation with two-pass Modified Gram-Schmidt subspace iteration + Rayleigh-Ritz.
//! - Multi-layer dynamical isometry profiling (`chi_1`, cumulative log gain, worst vanishing /
//!   exploding / rank-collapse layers) and per-input / per-output $L_2$ sensitivity maps.

mod exact;
mod matrix_free;
mod numerics;

#[cfg(test)]
mod tests;

use crate::session::{InspectError, InspectResult};

/// Type alias for a fallible linear map callback (`JVP` or `VJP`).
pub type LinearMapFn<'a> = &'a dyn Fn(&[f64]) -> InspectResult<Vec<f64>>;

/// Layer specification tuple accepted by [`JacobianLens::analyze_dynamical_isometry`]:
/// `(layer_name, in_dim, out_dim, jvp_fn, vjp_fn)`.
pub type LayerJacobianSpec<'a> = (&'a str, usize, usize, LinearMapFn<'a>, LinearMapFn<'a>);

// ============================================================================
// Configuration & Report Data Structures
// ============================================================================

/// Configuration for [`JacobianLens`] matrix-free estimation and anomaly thresholds.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JacobianLensConfig {
    pub power_iters: usize,
    pub top_k: usize,
    pub hutchinson_probes: usize,
    pub seed: u64,
    pub vanishing_threshold: f64,
    pub exploding_threshold: f64,
    pub ill_conditioned_threshold: f64,
    pub rank_collapse_ratio: f64,
}

impl Default for JacobianLensConfig {
    fn default() -> Self {
        Self {
            power_iters: 32,
            top_k: 8,
            hutchinson_probes: 32,
            seed: 0x51A0_7AC0,
            vanishing_threshold: 1e-3,
            exploding_threshold: 1e2,
            ill_conditioned_threshold: 1e4,
            rank_collapse_ratio: 0.15,
        }
    }
}

impl JacobianLensConfig {
    /// Validates that all iteration counts, probe counts, and diagnostic thresholds are valid.
    pub fn validate(&self) -> InspectResult<()> {
        if self.power_iters == 0 {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::power_iters must be > 0",
            ));
        }
        if self.top_k == 0 {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::top_k must be > 0",
            ));
        }
        if self.hutchinson_probes == 0 {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::hutchinson_probes must be > 0",
            ));
        }
        if !self.vanishing_threshold.is_finite() || self.vanishing_threshold < 0.0 {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::vanishing_threshold must be finite and >= 0",
            ));
        }
        if !self.exploding_threshold.is_finite() || self.exploding_threshold <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::exploding_threshold must be finite and > 0",
            ));
        }
        if !self.ill_conditioned_threshold.is_finite() || self.ill_conditioned_threshold < 1.0 {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::ill_conditioned_threshold must be finite and >= 1",
            ));
        }
        if !self.rank_collapse_ratio.is_finite()
            || self.rank_collapse_ratio <= 0.0
            || self.rank_collapse_ratio > 1.0
        {
            return Err(InspectError::InvalidArgument(
                "JacobianLensConfig::rank_collapse_ratio must be finite and in (0, 1]",
            ));
        }
        Ok(())
    }
}

/// Spectral summary of a single Jacobian matrix $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$.
#[derive(Debug, Clone)]
pub struct JacobianSpectrumReport {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Singular values in descending order.
    pub singular_values: Vec<f64>,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub frobenius_norm_sq: f64,
    pub frobenius_norm: f64,
    /// Mean squared singular gain $\chi_1 = \|J\|_F^2 / \text{in\_dim}$.
    pub mean_squared_gain_chi1: f64,
    /// Stable (numerical) rank $\|J\|_F^2 / \sigma_{\max}^2$.
    pub stable_rank: f64,
    /// Shannon effective rank $\exp(-\sum_i p_i \ln p_i)$ with $p_i = \sigma_i^2 / \sum_j \sigma_j^2$.
    pub effective_rank: f64,
    /// `true` if computed via exact Gram Jacobi SVD; `false` if matrix-free randomized.
    pub is_exact: bool,
}

/// Per-layer dynamical isometry summary inside a multi-layer stack.
#[derive(Debug, Clone)]
pub struct LayerIsometryRecord {
    pub layer_index: usize,
    pub layer_name: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub sigma_max: f64,
    pub sigma_min: f64,
    pub condition_number: f64,
    pub mean_squared_gain_chi1: f64,
    pub stable_rank: f64,
    pub log_sigma_max: f64,
    pub cumulative_log_gain: f64,
}

/// End-to-end dynamical isometry profile across an ordered stack of layers.
#[derive(Debug, Clone)]
pub struct DynamicalIsometryProfile {
    pub layers: Vec<LayerIsometryRecord>,
    pub total_log_gain: f64,
    pub worst_vanishing_layer: Option<usize>,
    pub worst_exploding_layer: Option<usize>,
    pub worst_rank_collapse_layer: Option<usize>,
}

/// Column/row $L_2$ sensitivity profile of a Jacobian matrix.
#[derive(Debug, Clone)]
pub struct SensitivityMap {
    pub in_dim: usize,
    pub out_dim: usize,
    /// Column $L_2$ norms $\|J_{\cdot, j}\|_2$ for $j \in [0, \text{in\_dim})$.
    pub input_l2_sensitivities: Vec<f64>,
    /// Row $L_2$ norms $\|J_{i, \cdot}\|_2$ for $i \in [0, \text{out\_dim})$.
    pub output_l2_sensitivities: Vec<f64>,
    /// Top influential `(input_index, l2_sensitivity)` pairs sorted descending.
    pub top_influential_inputs: Vec<(usize, f64)>,
}

// ============================================================================
// JacobianLens Analyzer
// ============================================================================

/// Exact and matrix-free Jacobian spectral analyzer and dynamical isometry profiler.
#[derive(Debug, Clone, Default)]
pub struct JacobianLens {
    config: JacobianLensConfig,
}
