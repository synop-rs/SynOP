use std::collections::HashMap;

use crate::session::{InspectError, InspectResult, OnlineWelfordState};
use crate::telemetry_reports::{InspectReport, SeverityLevel};

use super::{
    LayerFlowRatio, LayerNormHealth, LayerNormInput, NormCheckReport, NormCheckerConfig,
    TensorNormMetrics, BF16_MIN_NORMAL, FP8_E4M3_MAX_FINITE,
};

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
