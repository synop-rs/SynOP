//! Layer-wise Tensor Norm Health, Dynamic Range Headroom, Spectral Norm / Stable Rank,
//! Gradient Flow Ratios & Online Welford Spike Detection (`NormChecker`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`
//! in production paths, and NaN-safe float handling.

mod checker;

#[cfg(test)]
mod tests;

pub(crate) use checker::power_iteration_spectral;
pub use checker::NormChecker;

use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::InspectReport;

/// Maximum finite representable magnitude of FP8 E4M3 (`448.0`).
pub const FP8_E4M3_MAX_FINITE: f64 = 448.0;

/// Minimum positive normal value in BF16 (identical exponent range to IEEE-754 f32: `2^-126`).
pub const BF16_MIN_NORMAL: f64 = f32::MIN_POSITIVE as f64;

// ============================================================================
// Configuration
// ============================================================================

/// Thresholds and numerical controls for [`NormChecker`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NormCheckerConfig {
    /// Lower bound of healthy update-to-weight ratio `||ΔW||_2 / ||W||_2` (default `1e-5`).
    pub update_weight_ratio_min: f64,
    /// Upper bound of healthy update-to-weight ratio before warning (default `1e-2`).
    pub update_weight_ratio_max: f64,
    /// Critical update-to-weight ratio indicating parameter instability (default `1e-1`).
    pub update_weight_ratio_critical: f64,
    /// Warning threshold for gradient-to-weight ratio `||∇W||_2 / ||W||_2` (default `1.0`).
    pub grad_weight_ratio_warn: f64,
    /// Critical threshold for gradient-to-weight ratio (default `10.0`).
    pub grad_weight_ratio_critical: f64,
    /// Warning threshold for tensor crest factor `L_inf / RMS` (default `15.0`).
    pub crest_factor_warn: f64,
    /// Critical threshold for tensor crest factor `L_inf / RMS` (default `50.0`).
    pub crest_factor_critical: f64,
    /// Minimum healthy adjacent-layer gradient norm flow ratio (default `1e-2`).
    pub layer_flow_ratio_min: f64,
    /// Maximum healthy adjacent-layer gradient norm flow ratio (default `1e2`).
    pub layer_flow_ratio_max: f64,
    /// Warning threshold for dead / exact-zero fraction (default `0.5`).
    pub dead_fraction_warn: f64,
    /// Absolute z-score threshold for online gradient-norm spike detection (default `4.0`).
    pub z_score_spike_threshold: f64,
    /// Number of deterministic power-iteration steps for 2D spectral norm (default `20`).
    pub spectral_power_iters: usize,
    /// Small positive floor to prevent division by zero or `log(0)` (default `1e-12`).
    pub eps: f64,
}

impl Default for NormCheckerConfig {
    fn default() -> Self {
        Self {
            update_weight_ratio_min: 1e-5,
            update_weight_ratio_max: 1e-2,
            update_weight_ratio_critical: 1e-1,
            grad_weight_ratio_warn: 1.0,
            grad_weight_ratio_critical: 10.0,
            crest_factor_warn: 15.0,
            crest_factor_critical: 50.0,
            layer_flow_ratio_min: 1e-2,
            layer_flow_ratio_max: 1e2,
            dead_fraction_warn: 0.5,
            z_score_spike_threshold: 4.0,
            spectral_power_iters: 20,
            eps: 1e-12,
        }
    }
}

impl NormCheckerConfig {
    /// Validates all thresholds and numerical parameters.
    pub fn validate(&self) -> InspectResult<()> {
        if !self.eps.is_finite() || self.eps <= 0.0 {
            return Err(InspectError::InvalidArgument("eps must be finite and > 0"));
        }
        if !self.update_weight_ratio_min.is_finite()
            || !self.update_weight_ratio_max.is_finite()
            || !self.update_weight_ratio_critical.is_finite()
            || self.update_weight_ratio_min < 0.0
            || self.update_weight_ratio_max < self.update_weight_ratio_min
            || self.update_weight_ratio_critical < self.update_weight_ratio_max
        {
            return Err(InspectError::InvalidArgument(
                "update_weight_ratio thresholds must satisfy 0 <= min <= max <= critical",
            ));
        }
        if !self.grad_weight_ratio_warn.is_finite()
            || !self.grad_weight_ratio_critical.is_finite()
            || self.grad_weight_ratio_warn <= 0.0
            || self.grad_weight_ratio_critical < self.grad_weight_ratio_warn
        {
            return Err(InspectError::InvalidArgument(
                "grad_weight_ratio thresholds must satisfy 0 < warn <= critical",
            ));
        }
        if !self.crest_factor_warn.is_finite()
            || !self.crest_factor_critical.is_finite()
            || self.crest_factor_warn <= 0.0
            || self.crest_factor_critical < self.crest_factor_warn
        {
            return Err(InspectError::InvalidArgument(
                "crest_factor thresholds must satisfy 0 < warn <= critical",
            ));
        }
        if !self.layer_flow_ratio_min.is_finite()
            || !self.layer_flow_ratio_max.is_finite()
            || self.layer_flow_ratio_min <= 0.0
            || self.layer_flow_ratio_max < self.layer_flow_ratio_min
        {
            return Err(InspectError::InvalidArgument(
                "layer_flow_ratio bounds must satisfy 0 < min <= max",
            ));
        }
        if !self.dead_fraction_warn.is_finite()
            || self.dead_fraction_warn < 0.0
            || self.dead_fraction_warn > 1.0
        {
            return Err(InspectError::InvalidArgument(
                "dead_fraction_warn must lie in [0.0, 1.0]",
            ));
        }
        if !self.z_score_spike_threshold.is_finite() || self.z_score_spike_threshold <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "z_score_spike_threshold must be finite and > 0",
            ));
        }
        if self.spectral_power_iters == 0 {
            return Err(InspectError::InvalidArgument(
                "spectral_power_iters must be >= 1",
            ));
        }
        Ok(())
    }
}

// ============================================================================
// Metrics & Report Structures
// ============================================================================

/// Exact norm, sparsity, non-finite, dynamic-range headroom, and optional 2D spectral
/// statistics for a single tensor slice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TensorNormMetrics {
    pub numel: usize,
    pub l1_norm: f64,
    pub l2_norm: f64,
    pub linf_norm: f64,
    pub rms_norm: f64,
    /// Peak-to-RMS ratio `L_inf / RMS` (`0.0` if `rms_norm <= eps`).
    pub crest_factor: f64,
    /// Fraction of elements equal to `0.0`.
    pub zero_fraction: f64,
    /// Fraction of IEEE-754 f32 subnormal elements.
    pub subnormal_fraction: f64,
    pub nan_count: usize,
    pub pos_inf_count: usize,
    pub neg_inf_count: usize,
    /// Headroom below FP8 E4M3 saturation: `20 * log10(448.0 / max(L_inf, eps))`.
    /// Positive values indicate headroom in dB; negative values indicate overflow.
    pub fp8_e4m3_headroom_db: f64,
    /// Decades above BF16 minimum positive normal (`2^-126`):
    /// `log10(min_nonzero_finite_abs / BF16_MIN_NORMAL)` (`0.0` if no finite non-zero elements).
    /// Negative values indicate subnormal / underflow risk.
    pub bf16_min_normal_margin: f64,
    /// Largest singular value `sigma_max` estimated via deterministic power iteration (2D matrices).
    pub spectral_norm: Option<f64>,
    /// Stable rank `||W||_F^2 / sigma_max^2` (2D matrices).
    pub stable_rank: Option<f64>,
}

impl TensorNormMetrics {
    /// Returns `true` if any `NaN`, `+Inf`, or `-Inf` element was observed.
    pub const fn has_non_finite(&self) -> bool {
        self.nan_count > 0 || self.pos_inf_count > 0 || self.neg_inf_count > 0
    }

    /// Total number of non-finite elements.
    pub const fn non_finite_count(&self) -> usize {
        self.nan_count + self.pos_inf_count + self.neg_inf_count
    }
}

/// Borrowed per-layer input buffers passed to [`NormChecker::observe_step`].
#[derive(Debug, Clone, Copy)]
pub struct LayerNormInput<'a> {
    pub path_id: u32,
    pub layer_name: &'a str,
    pub weights: &'a [f32],
    pub weight_shape: Option<(usize, usize)>,
    pub grads: Option<&'a [f32]>,
    pub activations: Option<&'a [f32]>,
    pub updates: Option<&'a [f32]>,
}

impl<'a> LayerNormInput<'a> {
    /// Creates a minimal layer input with weights only.
    pub const fn new(path_id: u32, layer_name: &'a str, weights: &'a [f32]) -> Self {
        Self {
            path_id,
            layer_name,
            weights,
            weight_shape: None,
            grads: None,
            activations: None,
            updates: None,
        }
    }

    pub const fn with_weight_shape(mut self, rows: usize, cols: usize) -> Self {
        self.weight_shape = Some((rows, cols));
        self
    }

    pub const fn with_grads(mut self, grads: &'a [f32]) -> Self {
        self.grads = Some(grads);
        self
    }

    pub const fn with_activations(mut self, activations: &'a [f32]) -> Self {
        self.activations = Some(activations);
        self
    }

    pub const fn with_updates(mut self, updates: &'a [f32]) -> Self {
        self.updates = Some(updates);
        self
    }
}

/// Complete per-layer norm health record at a given training step.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerNormHealth {
    pub path_id: u32,
    pub layer_name: String,
    pub weight_norms: TensorNormMetrics,
    pub grad_norms: Option<TensorNormMetrics>,
    pub activation_norms: Option<TensorNormMetrics>,
    pub update_norms: Option<TensorNormMetrics>,
    pub update_to_weight_ratio: Option<f64>,
    pub grad_to_weight_ratio: Option<f64>,
    pub grad_norm_z_score: Option<f64>,
    pub clip_saturated: bool,
}

/// Gradient-norm propagation ratio between two consecutive layers with gradients.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerFlowRatio {
    pub from_layer: String,
    pub to_layer: String,
    /// `||∇_from||_2 / max(||∇_to||_2, eps)`.
    pub grad_norm_ratio: f64,
}

/// Aggregated step-level norm health report with automatic [`InspectReport`] findings.
#[derive(Debug, Clone)]
pub struct NormCheckReport {
    pub step: u64,
    pub layers: Vec<LayerNormHealth>,
    pub flow_ratios: Vec<LayerFlowRatio>,
    pub global_param_l2: f64,
    pub global_grad_l2: f64,
    pub clip_saturation_rate: f64,
    pub inspect_report: InspectReport,
}
