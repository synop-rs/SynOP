//! Layer-wise Tensor Norm Health, Dynamic Range Headroom, Spectral Norm / Stable Rank,
//! Gradient Flow Ratios & Online Welford Spike Detection (`NormChecker`).
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external dependencies, zero `.unwrap()`/`.expect()`
//! in production paths, and NaN-safe float handling.

use std::collections::HashMap;

use crate::session::{InspectError, InspectResult, OnlineWelfordState};
use crate::telemetry_reports::{InspectReport, SeverityLevel};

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

// ============================================================================
// NormChecker
// ============================================================================

/// Stateful layer-wise norm, dynamic range, spectral rank, and gradient-flow health monitor.
///
/// Tracks per-layer [`OnlineWelfordState`] over gradient L2 norms across steps so sudden
/// gradient spikes are detected with O(1) memory per layer.
#[derive(Debug, Clone)]
pub struct NormChecker {
    config: NormCheckerConfig,
    grad_welford: HashMap<u32, OnlineWelfordState>,
    observed_steps: u64,
    global_clip_hits: u64,
}

impl Default for NormChecker {
    fn default() -> Self {
        Self {
            config: NormCheckerConfig::default(),
            grad_welford: HashMap::new(),
            observed_steps: 0,
            global_clip_hits: 0,
        }
    }
}

impl NormChecker {
    /// Creates a new [`NormChecker`] after validating `config`.
    pub fn new(config: NormCheckerConfig) -> InspectResult<Self> {
        config.validate()?;
        Ok(Self {
            config,
            grad_welford: HashMap::new(),
            observed_steps: 0,
            global_clip_hits: 0,
        })
    }

    /// Returns the active configuration.
    pub const fn config(&self) -> &NormCheckerConfig {
        &self.config
    }

    /// Returns the online Welford history of gradient L2 norms for `path_id`, if observed.
    pub fn layer_grad_history(&self, path_id: u32) -> Option<&OnlineWelfordState> {
        self.grad_welford.get(&path_id)
    }

    /// Fraction of observed steps where `global_grad_l2` met or exceeded the clip threshold.
    pub fn global_clip_saturation_rate(&self) -> f64 {
        if self.observed_steps == 0 {
            0.0
        } else {
            (self.global_clip_hits as f64) / (self.observed_steps as f64)
        }
    }

    /// Clears accumulated per-layer online statistics and step counters.
    pub fn reset(&mut self) {
        self.grad_welford.clear();
        self.observed_steps = 0;
        self.global_clip_hits = 0;
    }

    /// Computes exact L1, L2, L_inf, RMS, crest factor, zero/subnormal/non-finite counts,
    /// FP8 E4M3 & BF16 dynamic-range headroom, and (for valid 2D shapes) deterministic
    /// power-iteration spectral norm `sigma_max` and stable rank `||W||_F^2 / sigma_max^2`.
    pub fn compute_tensor_norms(
        &self,
        data: &[f32],
        matrix_shape: Option<(usize, usize)>,
    ) -> TensorNormMetrics {
        let eps = self.config.eps.max(1e-30);
        let numel = data.len();
        if numel == 0 {
            return TensorNormMetrics {
                numel: 0,
                l1_norm: 0.0,
                l2_norm: 0.0,
                linf_norm: 0.0,
                rms_norm: 0.0,
                crest_factor: 0.0,
                zero_fraction: 0.0,
                subnormal_fraction: 0.0,
                nan_count: 0,
                pos_inf_count: 0,
                neg_inf_count: 0,
                fp8_e4m3_headroom_db: 20.0 * (FP8_E4M3_MAX_FINITE / eps).log10(),
                bf16_min_normal_margin: 0.0,
                spectral_norm: None,
                stable_rank: None,
            };
        }

        let mut l1_norm = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut linf_norm = 0.0f64;
        let mut min_nonzero_abs = f64::INFINITY;
        let mut finite_count = 0usize;
        let mut zero_count = 0usize;
        let mut subnormal_count = 0usize;
        let mut nan_count = 0usize;
        let mut pos_inf_count = 0usize;
        let mut neg_inf_count = 0usize;

        for &v32 in data {
            if v32.is_nan() {
                nan_count += 1;
                continue;
            }
            if v32.is_infinite() {
                if v32.is_sign_positive() {
                    pos_inf_count += 1;
                } else {
                    neg_inf_count += 1;
                }
                continue;
            }
            finite_count += 1;
            if v32 == 0.0 {
                zero_count += 1;
                continue;
            }
            if v32.is_subnormal() {
                subnormal_count += 1;
            }
            let ax = (v32 as f64).abs();
            l1_norm += ax;
            sum_sq += ax * ax;
            if ax > linf_norm {
                linf_norm = ax;
            }
            if ax < min_nonzero_abs {
                min_nonzero_abs = ax;
            }
        }

        let l2_norm = sum_sq.sqrt();
        let rms_norm = if finite_count > 0 {
            (sum_sq / (finite_count as f64)).sqrt()
        } else {
            0.0
        };
        let crest_factor = if rms_norm > eps {
            linf_norm / rms_norm
        } else {
            0.0
        };
        let numel_f = numel as f64;
        let zero_fraction = (zero_count as f64) / numel_f;
        let subnormal_fraction = (subnormal_count as f64) / numel_f;

        let fp8_denom = if linf_norm > eps { linf_norm } else { eps };
        let fp8_e4m3_headroom_db = 20.0 * (FP8_E4M3_MAX_FINITE / fp8_denom).log10();

        let bf16_min_normal_margin = if min_nonzero_abs.is_finite() && min_nonzero_abs > 0.0 {
            (min_nonzero_abs / BF16_MIN_NORMAL).log10()
        } else {
            0.0
        };

        let has_non_finite = nan_count > 0 || pos_inf_count > 0 || neg_inf_count > 0;
        let (spectral_norm, stable_rank) = match matrix_shape {
            Some((rows, cols))
                if !has_non_finite
                    && rows > 0
                    && cols > 0
                    && rows.saturating_mul(cols) == numel =>
            {
                let (sigma, srank) =
                    power_iteration_spectral(data, rows, cols, sum_sq, self.config.spectral_power_iters, eps);
                (Some(sigma), Some(srank))
            }
            _ => (None, None),
        };

        TensorNormMetrics {
            numel,
            l1_norm,
            l2_norm,
            linf_norm,
            rms_norm,
            crest_factor,
            zero_fraction,
            subnormal_fraction,
            nan_count,
            pos_inf_count,
            neg_inf_count,
            fp8_e4m3_headroom_db,
            bf16_min_normal_margin,
            spectral_norm,
            stable_rank,
        }
    }

    /// Evaluates one training step across all provided layers, updates per-layer Welford
    /// gradient baselines, computes adjacent gradient flow ratios, and generates structured
    /// [`InspectReport`] findings.
    pub fn observe_step(
        &mut self,
        step: u64,
        layers: &[LayerNormInput<'_>],
        grad_clip_threshold: Option<f64>,
    ) -> InspectResult<NormCheckReport> {
        if layers.is_empty() {
            return Err(InspectError::EmptyObservation(
                "NormChecker::observe_step requires at least one layer",
            ));
        }
        if let Some(th) = grad_clip_threshold {
            if !th.is_finite() || th <= 0.0 {
                return Err(InspectError::InvalidArgument(
                    "grad_clip_threshold must be finite and > 0",
                ));
            }
        }

        let eps = self.config.eps;
        let mut inspect_report = InspectReport::new(step);
        let mut layer_healths = Vec::with_capacity(layers.len());

        let mut global_param_sq = 0.0f64;
        let mut global_grad_sq = 0.0f64;
        let mut layers_with_grads = 0usize;
        let mut saturated_layers = 0usize;

        // Track `(layer_name, path_id, grad_l2)` for layers with finite gradients to compute flow ratios.
        let mut grad_flow_chain: Vec<(String, u32, f64)> = Vec::with_capacity(layers.len());

        for input in layers {
            let weight_norms = self.compute_tensor_norms(input.weights, input.weight_shape);
            let grad_norms = input.grads.map(|g| self.compute_tensor_norms(g, None));
            let activation_norms = input.activations.map(|a| self.compute_tensor_norms(a, None));
            let update_norms = input.updates.map(|u| self.compute_tensor_norms(u, None));

            if weight_norms.l2_norm.is_finite() {
                global_param_sq += weight_norms.l2_norm * weight_norms.l2_norm;
            }

            // 1. Non-finite checks (Critical)
            Self::check_non_finite(&mut inspect_report, input.path_id, input.layer_name, "weights", &weight_norms);
            if let Some(ref gn) = grad_norms {
                Self::check_non_finite(&mut inspect_report, input.path_id, input.layer_name, "grads", gn);
            }
            if let Some(ref an) = activation_norms {
                Self::check_non_finite(&mut inspect_report, input.path_id, input.layer_name, "activations", an);
            }
            if let Some(ref un) = update_norms {
                Self::check_non_finite(&mut inspect_report, input.path_id, input.layer_name, "updates", un);
            }

            // 2. Crest factor checks (Warn / Critical)
            self.check_crest(&mut inspect_report, input.path_id, input.layer_name, "weights", &weight_norms);
            if let Some(ref gn) = grad_norms {
                self.check_crest(&mut inspect_report, input.path_id, input.layer_name, "grads", gn);
            }
            if let Some(ref an) = activation_norms {
                self.check_crest(&mut inspect_report, input.path_id, input.layer_name, "activations", an);
            }

            // 3. FP8 headroom & subnormal underflow warnings
            if weight_norms.numel > 0 && !weight_norms.has_non_finite() && weight_norms.fp8_e4m3_headroom_db < 0.0 {
                inspect_report.push_finding(
                    SeverityLevel::Warn,
                    "fp8_overflow_risk",
                    input.path_id,
                    format!(
                        "layer '{}' weights exceed FP8 E4M3 range (headroom={:.2} dB, L_inf={:.3e})",
                        input.layer_name, weight_norms.fp8_e4m3_headroom_db, weight_norms.linf_norm
                    ),
                );
            }
            if let Some(ref an) = activation_norms {
                if an.numel > 0 && !an.has_non_finite() && an.fp8_e4m3_headroom_db < 0.0 {
                    inspect_report.push_finding(
                        SeverityLevel::Warn,
                        "fp8_overflow_risk",
                        input.path_id,
                        format!(
                            "layer '{}' activations exceed FP8 E4M3 range (headroom={:.2} dB, L_inf={:.3e})",
                            input.layer_name, an.fp8_e4m3_headroom_db, an.linf_norm
                        ),
                    );
                }
                if an.numel > 0 && an.zero_fraction > self.config.dead_fraction_warn {
                    inspect_report.push_finding(
                        SeverityLevel::Warn,
                        "dead_neurons",
                        input.path_id,
                        format!(
                            "layer '{}' dead activation fraction {:.1}% exceeds warn threshold {:.1}%",
                            input.layer_name,
                            an.zero_fraction * 100.0,
                            self.config.dead_fraction_warn * 100.0
                        ),
                    );
                }
            }

            // 4. Ratios: update/weight and grad/weight
            let weight_denom = if weight_norms.l2_norm > eps {
                weight_norms.l2_norm
            } else {
                eps
            };

            let update_to_weight_ratio = update_norms.as_ref().map(|un| un.l2_norm / weight_denom);
            if let Some(ratio) = update_to_weight_ratio {
                if ratio.is_finite() {
                    if ratio > self.config.update_weight_ratio_critical {
                        inspect_report.push_finding(
                            SeverityLevel::Critical,
                            "update_weight_ratio",
                            input.path_id,
                            format!(
                                "layer '{}' update/weight ratio {:.3e} exceeds critical {:.3e}",
                                input.layer_name, ratio, self.config.update_weight_ratio_critical
                            ),
                        );
                    } else if ratio > self.config.update_weight_ratio_max {
                        inspect_report.push_finding(
                            SeverityLevel::Warn,
                            "update_weight_ratio",
                            input.path_id,
                            format!(
                                "layer '{}' update/weight ratio {:.3e} exceeds max {:.3e}",
                                input.layer_name, ratio, self.config.update_weight_ratio_max
                            ),
                        );
                    } else if ratio < self.config.update_weight_ratio_min && weight_norms.l2_norm > eps {
                        inspect_report.push_finding(
                            SeverityLevel::Warn,
                            "update_weight_ratio",
                            input.path_id,
                            format!(
                                "layer '{}' update/weight ratio {:.3e} below min {:.3e} (stalled)",
                                input.layer_name, ratio, self.config.update_weight_ratio_min
                            ),
                        );
                    }
                }
            }

            let grad_to_weight_ratio = grad_norms.as_ref().map(|gn| gn.l2_norm / weight_denom);
            if let Some(ratio) = grad_to_weight_ratio {
                if ratio.is_finite() {
                    if ratio > self.config.grad_weight_ratio_critical {
                        inspect_report.push_finding(
                            SeverityLevel::Critical,
                            "grad_weight_ratio",
                            input.path_id,
                            format!(
                                "layer '{}' grad/weight ratio {:.3e} exceeds critical {:.3e}",
                                input.layer_name, ratio, self.config.grad_weight_ratio_critical
                            ),
                        );
                    } else if ratio > self.config.grad_weight_ratio_warn {
                        inspect_report.push_finding(
                            SeverityLevel::Warn,
                            "grad_weight_ratio",
                            input.path_id,
                            format!(
                                "layer '{}' grad/weight ratio {:.3e} exceeds warn {:.3e}",
                                input.layer_name, ratio, self.config.grad_weight_ratio_warn
                            ),
                        );
                    }
                }
            }

            // 5. Gradient tracking: online Welford z-score spike, dead grads, subnormals, clipping, flow
            let mut grad_norm_z_score = None;
            let mut clip_saturated = false;

            if let Some(ref gn) = grad_norms {
                layers_with_grads += 1;
                if gn.l2_norm.is_finite() {
                    global_grad_sq += gn.l2_norm * gn.l2_norm;
                }
                if gn.numel > 0 && gn.zero_fraction > self.config.dead_fraction_warn {
                    inspect_report.push_finding(
                        SeverityLevel::Warn,
                        "dead_gradients",
                        input.path_id,
                        format!(
                            "layer '{}' zero gradient fraction {:.1}% exceeds warn threshold {:.1}%",
                            input.layer_name,
                            gn.zero_fraction * 100.0,
                            self.config.dead_fraction_warn * 100.0
                        ),
                    );
                }
                if gn.numel > 0 && gn.subnormal_fraction > 0.01 {
                    inspect_report.push_finding(
                        SeverityLevel::Warn,
                        "subnormal_underflow",
                        input.path_id,
                        format!(
                            "layer '{}' gradient subnormal fraction {:.2}% indicates underflow risk",
                            input.layer_name,
                            gn.subnormal_fraction * 100.0
                        ),
                    );
                }

                if let Some(th) = grad_clip_threshold {
                    if gn.l2_norm >= th * (1.0 - 1e-6) {
                        clip_saturated = true;
                        saturated_layers += 1;
                        inspect_report.push_finding(
                            SeverityLevel::Warn,
                            "grad_clip_saturation",
                            input.path_id,
                            format!(
                                "layer '{}' grad L2 {:.4e} saturated clip threshold {:.4e}",
                                input.layer_name, gn.l2_norm, th
                            ),
                        );
                    }
                }

                if !gn.has_non_finite() && gn.l2_norm.is_finite() {
                    grad_flow_chain.push((input.layer_name.to_string(), input.path_id, gn.l2_norm));

                    let state = self
                        .grad_welford
                        .entry(input.path_id)
                        .or_insert_with(OnlineWelfordState::new);

                    if state.count >= 3 {
                        let std = state.std();
                        let diff = gn.l2_norm - state.mean;
                        let z = if std > eps {
                            diff / std
                        } else if diff.abs() > eps {
                            // Zero-variance baseline followed by a sudden jump.
                            diff.signum() * (diff.abs() / eps).min(1e6)
                        } else {
                            0.0
                        };
                        grad_norm_z_score = Some(z);
                        if z.abs() > self.config.z_score_spike_threshold {
                            inspect_report.push_finding(
                                SeverityLevel::Warn,
                                "grad_norm_spike",
                                input.path_id,
                                format!(
                                    "layer '{}' grad L2 {:.4e} spiked (z={:.2}, baseline mean={:.4e}, std={:.4e})",
                                    input.layer_name, gn.l2_norm, z, state.mean, std
                                ),
                            );
                        }
                    }

                    let sample_f32 = gn.l2_norm as f32;
                    if sample_f32.is_finite() {
                        state.update_slice(&[sample_f32]);
                    }
                }
            }

            layer_healths.push(LayerNormHealth {
                path_id: input.path_id,
                layer_name: input.layer_name.to_string(),
                weight_norms,
                grad_norms,
                activation_norms,
                update_norms,
                update_to_weight_ratio,
                grad_to_weight_ratio,
                grad_norm_z_score,
                clip_saturated,
            });
        }

        // 6. Adjacent-layer gradient flow ratios
        let mut flow_ratios = Vec::with_capacity(grad_flow_chain.len().saturating_sub(1));
        for pair in grad_flow_chain.windows(2) {
            let (ref from_name, from_id, from_l2) = pair[0];
            let (ref to_name, _to_id, to_l2) = pair[1];
            let denom = if to_l2 > eps { to_l2 } else { eps };
            let ratio = from_l2 / denom;
            flow_ratios.push(LayerFlowRatio {
                from_layer: from_name.clone(),
                to_layer: to_name.clone(),
                grad_norm_ratio: ratio,
            });

            let severe_min = self.config.layer_flow_ratio_min * 0.1;
            let severe_max = self.config.layer_flow_ratio_max * 10.0;
            if ratio < severe_min || ratio > severe_max {
                let kind = if ratio < severe_min { "vanishing" } else { "exploding" };
                inspect_report.push_finding(
                    SeverityLevel::Critical,
                    "gradient_flow",
                    from_id,
                    format!(
                        "severe {kind} gradient flow '{}' -> '{}': ratio={:.3e} (bounds [{:.1e}, {:.1e}])",
                        from_name, to_name, ratio, self.config.layer_flow_ratio_min, self.config.layer_flow_ratio_max
                    ),
                );
            } else if ratio < self.config.layer_flow_ratio_min || ratio > self.config.layer_flow_ratio_max {
                let kind = if ratio < self.config.layer_flow_ratio_min { "vanishing" } else { "exploding" };
                inspect_report.push_finding(
                    SeverityLevel::Warn,
                    "gradient_flow",
                    from_id,
                    format!(
                        "{kind} gradient flow '{}' -> '{}': ratio={:.3e} (bounds [{:.1e}, {:.1e}])",
                        from_name, to_name, ratio, self.config.layer_flow_ratio_min, self.config.layer_flow_ratio_max
                    ),
                );
            }
        }

        let global_param_l2 = global_param_sq.sqrt();
        let global_grad_l2 = global_grad_sq.sqrt();
        let clip_saturation_rate = if layers_with_grads > 0 {
            (saturated_layers as f64) / (layers_with_grads as f64)
        } else {
            0.0
        };

        self.observed_steps = self.observed_steps.saturating_add(1);
        if let Some(th) = grad_clip_threshold {
            if global_grad_l2 >= th * (1.0 - 1e-6) {
                self.global_clip_hits = self.global_clip_hits.saturating_add(1);
            }
        }

        Ok(NormCheckReport {
            step,
            layers: layer_healths,
            flow_ratios,
            global_param_l2,
            global_grad_l2,
            clip_saturation_rate,
            inspect_report,
        })
    }

    fn check_non_finite(
        report: &mut InspectReport,
        path_id: u32,
        layer_name: &str,
        tensor_kind: &str,
        metrics: &TensorNormMetrics,
    ) {
        if metrics.has_non_finite() {
            report.push_finding(
                SeverityLevel::Critical,
                "non_finite",
                path_id,
                format!(
                    "layer '{}' {tensor_kind} contains non-finite values (nan={}, +inf={}, -inf={})",
                    layer_name, metrics.nan_count, metrics.pos_inf_count, metrics.neg_inf_count
                ),
            );
        }
    }

    fn check_crest(
        &self,
        report: &mut InspectReport,
        path_id: u32,
        layer_name: &str,
        tensor_kind: &str,
        metrics: &TensorNormMetrics,
    ) {
        if !metrics.crest_factor.is_finite() {
            return;
        }
        if metrics.crest_factor > self.config.crest_factor_critical {
            report.push_finding(
                SeverityLevel::Critical,
                "crest_factor",
                path_id,
                format!(
                    "layer '{}' {tensor_kind} crest factor {:.2} exceeds critical {:.2}",
                    layer_name, metrics.crest_factor, self.config.crest_factor_critical
                ),
            );
        } else if metrics.crest_factor > self.config.crest_factor_warn {
            report.push_finding(
                SeverityLevel::Warn,
                "crest_factor",
                path_id,
                format!(
                    "layer '{}' {tensor_kind} crest factor {:.2} exceeds warn {:.2}",
                    layer_name, metrics.crest_factor, self.config.crest_factor_warn
                ),
            );
        }
    }
}

// ============================================================================
// Deterministic Power Iteration for 2D Spectral Norm & Stable Rank
// ============================================================================

/// Deterministic SplitMix64 generator used to initialize the power-iteration vector
/// so it is never trivially orthogonal to symmetric/constant singular subspaces.
#[inline]
fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn power_iteration_spectral(
    data: &[f32],
    rows: usize,
    cols: usize,
    fro_sq: f64,
    iters: usize,
    eps: f64,
) -> (f64, f64) {
    if fro_sq <= eps * eps {
        return (0.0, 0.0);
    }

    // Initialize deterministic unit vector v in R^cols.
    let mut seed = 0x51A7_C0DE_1234_5678u64
        ^ (rows as u64).rotate_left(19)
        ^ (cols as u64).rotate_left(7);
    let mut v = vec![0.0f64; cols];
    let mut v_sq = 0.0f64;
    for slot in &mut v {
        let bits = splitmix64(&mut seed);
        // Map top 53 bits to [-1.0, 1.0].
        let unit = ((bits >> 11) as f64) * (1.0 / ((1u64 << 53) as f64));
        let val = 2.0 * unit - 1.0;
        *slot = val;
        v_sq += val * val;
    }
    if v_sq <= eps * eps {
        v[0] = 1.0;
        v_sq = 1.0;
    }
    let inv_v = 1.0 / v_sq.sqrt();
    for slot in &mut v {
        *slot *= inv_v;
    }

    let mut u = vec![0.0f64; rows];
    let n_iters = iters.max(1);

    for _ in 0..n_iters {
        // u = W * v
        let mut u_sq = 0.0f64;
        for (r, u_r) in u.iter_mut().enumerate() {
            let row_slice = &data[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for (&w, &vj) in row_slice.iter().zip(v.iter()) {
                acc += (w as f64) * vj;
            }
            *u_r = acc;
            u_sq += acc * acc;
        }
        let u_norm = u_sq.sqrt();
        if u_norm <= eps {
            return (0.0, 0.0);
        }
        let inv_u = 1.0 / u_norm;
        for u_r in &mut u {
            *u_r *= inv_u;
        }

        // v = W^T * u
        for slot in &mut v {
            *slot = 0.0;
        }
        for (r, &u_r) in u.iter().enumerate() {
            let row_slice = &data[r * cols..(r + 1) * cols];
            for (vj, &w) in v.iter_mut().zip(row_slice.iter()) {
                *vj += (w as f64) * u_r;
            }
        }
        let v_norm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if v_norm <= eps {
            return (0.0, 0.0);
        }
        let inv_v = 1.0 / v_norm;
        for vj in &mut v {
            *vj *= inv_v;
        }
    }

    // Final sigma_max = ||W * v||_2
    let mut sigma_sq = 0.0f64;
    for r in 0..rows {
        let row_slice = &data[r * cols..(r + 1) * cols];
        let mut acc = 0.0f64;
        for (&w, &vj) in row_slice.iter().zip(v.iter()) {
            acc += (w as f64) * vj;
        }
        sigma_sq += acc * acc;
    }
    let sigma_max = sigma_sq.sqrt();
    let max_rank = rows.min(cols) as f64;
    let stable_rank = if sigma_max > eps {
        (fro_sq / (sigma_max * sigma_max)).clamp(1.0, max_rank)
    } else {
        0.0
    };
    (sigma_max, stable_rank)
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compute_tensor_norms_exact_values_and_headroom() {
        let checker = NormChecker::default();
        let data = [3.0f32, -4.0, 0.0, 0.0];
        let m = checker.compute_tensor_norms(&data, None);

        assert_eq!(m.numel, 4);
        assert!((m.l1_norm - 7.0).abs() < 1e-12);
        assert!((m.l2_norm - 5.0).abs() < 1e-12);
        assert!((m.linf_norm - 4.0).abs() < 1e-12);
        // RMS = sqrt((9 + 16) / 4) = 2.5
        assert!((m.rms_norm - 2.5).abs() < 1e-12);
        // Crest = 4.0 / 2.5 = 1.6
        assert!((m.crest_factor - 1.6).abs() < 1e-12);
        assert!((m.zero_fraction - 0.5).abs() < 1e-12);
        assert_eq!(m.subnormal_fraction, 0.0);
        assert!(!m.has_non_finite());
        let expected_db = 20.0 * (448.0f64 / 4.0).log10();
        assert!((m.fp8_e4m3_headroom_db - expected_db).abs() < 1e-9);
        assert!(m.bf16_min_normal_margin > 37.0);
        assert!(m.spectral_norm.is_none());
        assert!(m.stable_rank.is_none());
    }

    #[test]
    fn test_spectral_norm_and_stable_rank_2d_diagonal_and_rank1() {
        let checker = NormChecker::default();

        // 3x3 diagonal matrix diag(5, 3, 1): sigma_max = 5, ||W||_F^2 = 35, srank = 35/25 = 1.4
        let diag = [5.0f32, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0];
        let m = checker.compute_tensor_norms(&diag, Some((3, 3)));
        let sigma = m.spectral_norm.expect("spectral_norm present");
        let srank = m.stable_rank.expect("stable_rank present");
        assert!((sigma - 5.0).abs() < 1e-4, "sigma={sigma}");
        assert!((srank - 1.4).abs() < 1e-3, "srank={srank}");

        // 4x4 identity: sigma_max = 1.0, stable_rank = 4.0
        let eye = [
            1.0f32, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
        ];
        let m_eye = checker.compute_tensor_norms(&eye, Some((4, 4)));
        assert!((m_eye.spectral_norm.expect("sigma") - 1.0).abs() < 1e-6);
        assert!((m_eye.stable_rank.expect("srank") - 4.0).abs() < 1e-5);

        // Rank-1 outer product [1, 2]^T * [3, 4] = [[3, 4], [6, 8]]: sigma_max = sqrt(5)*5 = sqrt(125), srank = 1.0
        let rank1 = [3.0f32, 4.0, 6.0, 8.0];
        let m_r1 = checker.compute_tensor_norms(&rank1, Some((2, 2)));
        assert!((m_r1.spectral_norm.expect("sigma") - 125.0f64.sqrt()).abs() < 1e-5);
        assert!((m_r1.stable_rank.expect("srank") - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_non_finite_and_subnormal_detection() {
        let checker = NormChecker::default();
        let sub = f32::from_bits(1); // smallest positive f32 subnormal
        assert!(sub.is_subnormal());
        let data = [1.0f32, f32::NAN, f32::INFINITY, f32::NEG_INFINITY, sub];
        let m = checker.compute_tensor_norms(&data, Some((1, 5)));

        assert_eq!(m.nan_count, 1);
        assert_eq!(m.pos_inf_count, 1);
        assert_eq!(m.neg_inf_count, 1);
        assert!(m.has_non_finite());
        assert!((m.subnormal_fraction - 0.2).abs() < 1e-12);
        // Subnormal is below BF16 min normal => negative margin in decades
        assert!(m.bf16_min_normal_margin < 0.0);
        // Spectral norm skipped when non-finite values exist
        assert!(m.spectral_norm.is_none());
    }

    #[test]
    fn test_observe_step_findings_and_welford_spike_detection() {
        let mut checker = NormChecker::new(NormCheckerConfig::default()).expect("valid config");
        let weights = [1.0f32, 1.0, 1.0, 1.0]; // L2 = 2.0
        let healthy_update = [0.001f32, 0.001, 0.001, 0.001]; // L2 = 0.002 => ratio 1e-3 (healthy)

        // Feed 5 steady baseline steps with slight jitter so Welford establishes mean/std.
        let baseline_grads = [
            [0.10f32, 0.10, 0.10, 0.10],
            [0.11f32, 0.10, 0.10, 0.10],
            [0.09f32, 0.10, 0.10, 0.10],
            [0.10f32, 0.11, 0.10, 0.10],
            [0.10f32, 0.09, 0.10, 0.10],
        ];
        for (step, g) in baseline_grads.iter().enumerate() {
            let input = LayerNormInput::new(1, "block0.proj", &weights)
                .with_weight_shape(2, 2)
                .with_grads(g)
                .with_updates(&healthy_update);
            let rep = checker.observe_step(step as u64, &[input], Some(1.0)).expect("step ok");
            assert!(!rep.inspect_report.has_critical());
            assert_eq!(rep.clip_saturation_rate, 0.0);
        }

        // Step 5: huge gradient spike + critical update/weight ratio (> 0.1) + dead activations
        let spike_grad = [5.0f32, 5.0, 5.0, 5.0]; // L2 = 10.0 >> baseline ~0.2, saturates clip 1.0
        let huge_update = [0.5f32, 0.5, 0.5, 0.5]; // L2 = 1.0 => ratio 0.5 > 0.1 (Critical)
        let dead_act = [0.0f32, 0.0, 0.0, 1.0]; // 75% dead > 50% (Warn)
        let input = LayerNormInput::new(1, "block0.proj", &weights)
            .with_grads(&spike_grad)
            .with_updates(&huge_update)
            .with_activations(&dead_act);

        let rep = checker.observe_step(5, &[input], Some(1.0)).expect("step 5 ok");
        assert!(rep.inspect_report.has_critical());
        assert!(rep.layers[0].clip_saturated);
        assert!((rep.clip_saturation_rate - 1.0).abs() < 1e-12);
        let z = rep.layers[0].grad_norm_z_score.expect("z-score computed");
        assert!(z > 10.0, "expected huge spike z-score, got {z}");

        let categories: Vec<&str> = rep
            .inspect_report
            .findings
            .iter()
            .map(|f| f.category)
            .collect();
        assert!(categories.contains(&"grad_norm_spike"));
        assert!(categories.contains(&"update_weight_ratio"));
        assert!(categories.contains(&"dead_neurons"));
        assert!(categories.contains(&"grad_clip_saturation"));
    }

    #[test]
    fn test_adjacent_layer_gradient_flow_ratios() {
        let mut checker = NormChecker::default();
        let w = [1.0f32; 4];
        let g0 = [1e-4f32; 4]; // L2 = 2e-4
        let g1 = [1.0f32; 4]; // L2 = 2.0 => ratio g0/g1 = 1e-4 < 1e-3 (Critical vanishing!)
        let g2 = [1.0f32; 4]; // L2 = 2.0 => ratio g1/g2 = 1.0 (Healthy)

        let inputs = [
            LayerNormInput::new(0, "layer0", &w).with_grads(&g0),
            LayerNormInput::new(1, "layer1", &w).with_grads(&g1),
            LayerNormInput::new(2, "layer2", &w).with_grads(&g2),
        ];
        let rep = checker.observe_step(0, &inputs, None).expect("observe ok");
        assert_eq!(rep.flow_ratios.len(), 2);
        assert!((rep.flow_ratios[0].grad_norm_ratio - 1e-4).abs() < 1e-7);
        assert!((rep.flow_ratios[1].grad_norm_ratio - 1.0).abs() < 1e-7);
        assert!(rep.inspect_report.has_critical());
        assert!(rep
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "gradient_flow" && f.severity == SeverityLevel::Critical));
    }

    #[test]
    fn test_crest_factor_and_fp8_overflow_and_validation() {
        let mut checker = NormChecker::default();
        // 1000 elements: one outlier 600.0 (exceeds FP8 E4M3 448.0), rest 0.1
        let mut outlier_w = vec![0.1f32; 1000];
        outlier_w[0] = 600.0;
        let input = LayerNormInput::new(7, "attn.q_proj", &outlier_w);
        let rep = checker.observe_step(0, &[input], None).expect("ok");

        let wn = &rep.layers[0].weight_norms;
        assert!(wn.crest_factor > 30.0);
        assert!(wn.fp8_e4m3_headroom_db < 0.0);
        assert!(rep
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "crest_factor"));
        assert!(rep
            .inspect_report
            .findings
            .iter()
            .any(|f| f.category == "fp8_overflow_risk"));

        // Empty layers rejected cleanly without panic
        assert!(checker.observe_step(1, &[], None).is_err());
        // Invalid clip threshold rejected cleanly
        assert!(checker.observe_step(1, &[input], Some(-1.0)).is_err());
        assert!(checker.observe_step(1, &[input], Some(f64::NAN)).is_err());
        // Invalid config rejected cleanly
        let bad_cfg = NormCheckerConfig {
            spectral_power_iters: 0,
            ..NormCheckerConfig::default()
        };
        assert!(NormChecker::new(bad_cfg).is_err());
    }
}
