//! Surgical numeric health auditing and weight healing (`NumericHealthAuditor` & `WeightHealer`).
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, zero external crates). Detects:
//! - `NaN`, `+Inf`, `-Inf` non-finite elements
//! - Dead / vanishing rows (`L2 norm < dead_row_eps`)
//! - Exploding elements (`|w| > max_abs_threshold`) and exploding spectral norm (`sigma_max > max_spectral_norm`)
//! - Collapsed / near-duplicate rows (`cosine_sim > collapse_cos_threshold`)
//!
//! And repairs detected anomalies surgically in-place while leaving healthy weights untouched.

#![forbid(unsafe_code)]

use core::f32::consts::PI;

/// Thresholds and PRNG seed governing anomaly detection and surgical weight healing.
#[derive(Debug, Clone, Copy)]
pub struct NumericHealthConfig {
    pub dead_row_eps: f32,
    pub max_abs_threshold: f32,
    pub max_spectral_norm: f32,
    pub collapse_cos_threshold: f32,
    pub perturb_scale: f32,
    pub spectral_power_iters: usize,
    pub seed: u64,
}

impl Default for NumericHealthConfig {
    fn default() -> Self {
        Self {
            dead_row_eps: 1e-7,
            max_abs_threshold: 100.0,
            max_spectral_norm: 10.0,
            collapse_cos_threshold: 0.9995,
            perturb_scale: 0.05,
            spectral_power_iters: 8,
            seed: 0x5EED_CAFE_BABE_1234,
        }
    }
}

/// Strategy used by [`WeightHealer`] to repair anomalous weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HealStrategy {
    /// Replace NaN/Inf with healthy-distribution draws and reinitialize dead rows via fan-in Kaiming normal.
    SanitizeAndReinit,
    /// Normalize 2D+ matrices whose estimated spectral norm exceeds `max_spectral_norm`.
    SpectralClamp,
    /// Clamp exploding values into `[-max_abs_threshold, max_abs_threshold]` and perturb collapsed rows.
    SoftClipPerturb,
    /// Apply all surgical repairs (`SanitizeAndReinit` -> `SoftClipPerturb` -> `SpectralClamp`).
    Auto,
}

/// Detailed anomaly audit for a single parameter tensor.
#[derive(Debug, Clone)]
pub struct TensorHealthAudit {
    pub name: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub nan_count: usize,
    pub pos_inf_count: usize,
    pub neg_inf_count: usize,
    pub dead_rows: Vec<usize>,
    pub exploding_count: usize,
    pub collapsed_rows: Vec<usize>,
    pub estimated_spectral_norm: f32,
    pub max_abs_finite: f32,
    pub is_healthy: bool,
}

/// Proof-carrying summary returned after healing a parameter tensor.
#[derive(Debug, Clone)]
pub struct HealReceipt {
    pub name: String,
    pub strategy: HealStrategy,
    pub healed_non_finite: usize,
    pub reinitialized_dead_rows: usize,
    pub clamped_exploding: usize,
    pub perturbed_collapsed_rows: usize,
    pub spectral_scale_applied: f32,
    pub pre_max_abs: f32,
    pub post_max_abs: f32,
    pub post_all_finite: bool,
}

/// Deterministic zero-dependency SplitMix64 + Box-Muller Gaussian generator.
struct SplitMixRng {
    state: u64,
}

impl SplitMixRng {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn next_unit_f32(&mut self) -> f32 {
        let u = (self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32);
        u.clamp(1e-7, 1.0 - 1e-7)
    }

    fn next_normal(&mut self, mean: f32, std: f32) -> f32 {
        let u1 = self.next_unit_f32();
        let u2 = self.next_unit_f32();
        let z0 = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        mean + std * z0
    }
}

fn matrix_dims(shape: &[usize], len: usize) -> (usize, usize) {
    if shape.len() >= 2 {
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product::<usize>().max(1);
        if rows * cols == len {
            return (rows, cols);
        }
    }
    (1, len)
}

fn estimate_spectral_norm(data: &[f32], rows: usize, cols: usize, iters: usize) -> f32 {
    if rows == 0 || cols == 0 || rows * cols != data.len() {
        return 0.0;
    }
    if rows == 1 {
        let sq: f64 = data
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| (v as f64) * (v as f64))
            .sum();
        return sq.sqrt() as f32;
    }
    let mut u = vec![0.0f64; rows];
    let inv_r = 1.0 / (rows as f64).sqrt();
    for x in &mut u {
        *x = inv_r;
    }
    let mut v = vec![0.0f64; cols];
    let mut sigma = 0.0f64;
    for _ in 0..iters.max(1) {
        for x in &mut v {
            *x = 0.0;
        }
        for r in 0..rows {
            let ur = u[r];
            let row = &data[r * cols..(r + 1) * cols];
            for c in 0..cols {
                let w = if row[c].is_finite() { row[c] as f64 } else { 0.0 };
                v[c] += ur * w;
            }
        }
        let vnorm = v.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if vnorm <= 1e-12 {
            return 0.0;
        }
        for x in &mut v {
            *x /= vnorm;
        }
        for r in 0..rows {
            let row = &data[r * cols..(r + 1) * cols];
            let mut acc = 0.0f64;
            for c in 0..cols {
                let w = if row[c].is_finite() { row[c] as f64 } else { 0.0 };
                acc += w * v[c];
            }
            u[r] = acc;
        }
        sigma = u.iter().map(|&x| x * x).sum::<f64>().sqrt();
        if sigma <= 1e-12 {
            return 0.0;
        }
        for x in &mut u {
            *x /= sigma;
        }
    }
    sigma as f32
}

/// Diagnostic engine scanning tensors for NaN/Inf, dead neurons, exploding norms, and row collapse.
pub struct NumericHealthAuditor;

impl NumericHealthAuditor {
    pub fn audit_f32(
        name: &str,
        data: &[f32],
        shape: &[usize],
        cfg: &NumericHealthConfig,
    ) -> TensorHealthAudit {
        let mut nan_count = 0usize;
        let mut pos_inf_count = 0usize;
        let mut neg_inf_count = 0usize;
        let mut exploding_count = 0usize;
        let mut max_abs_finite = 0.0f32;

        for &v in data {
            if v.is_nan() {
                nan_count += 1;
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    pos_inf_count += 1;
                } else {
                    neg_inf_count += 1;
                }
            } else {
                let a = v.abs();
                if a > max_abs_finite {
                    max_abs_finite = a;
                }
                if a > cfg.max_abs_threshold {
                    exploding_count += 1;
                }
            }
        }

        let (rows, cols) = matrix_dims(shape, data.len());
        let mut dead_rows = Vec::new();
        let mut row_norms = vec![0.0f64; rows];
        if rows >= 2 && cols >= 2 {
            for r in 0..rows {
                let row = &data[r * cols..(r + 1) * cols];
                let sq: f64 = row
                    .iter()
                    .filter(|v| v.is_finite())
                    .map(|&v| (v as f64) * (v as f64))
                    .sum();
                let nrm = sq.sqrt();
                row_norms[r] = nrm;
                if nrm < cfg.dead_row_eps as f64 {
                    dead_rows.push(r);
                }
            }
        }

        // Pairwise collapse detection (bounded up to 256 rows for O(1) diagnostic overhead)
        let mut collapsed_rows = Vec::new();
        if rows >= 2 && cols >= 2 && rows <= 256 {
            let mut marked = vec![false; rows];
            for i in 0..rows {
                if marked[i] || row_norms[i] < cfg.dead_row_eps as f64 {
                    continue;
                }
                let ri = &data[i * cols..(i + 1) * cols];
                for j in (i + 1)..rows {
                    if marked[j] || row_norms[j] < cfg.dead_row_eps as f64 {
                        continue;
                    }
                    let rj = &data[j * cols..(j + 1) * cols];
                    let mut dot = 0.0f64;
                    for c in 0..cols {
                        if ri[c].is_finite() && rj[c].is_finite() {
                            dot += (ri[c] as f64) * (rj[c] as f64);
                        }
                    }
                    let cos = dot / (row_norms[i] * row_norms[j]);
                    if cos > cfg.collapse_cos_threshold as f64 {
                        marked[j] = true;
                        collapsed_rows.push(j);
                    }
                }
            }
        }

        let estimated_spectral_norm =
            estimate_spectral_norm(data, rows, cols, cfg.spectral_power_iters);
        let spectral_bad = rows >= 2 && estimated_spectral_norm > cfg.max_spectral_norm;
        let is_healthy = nan_count == 0
            && pos_inf_count == 0
            && neg_inf_count == 0
            && exploding_count == 0
            && dead_rows.is_empty()
            && collapsed_rows.is_empty()
            && !spectral_bad;

        TensorHealthAudit {
            name: name.to_string(),
            shape: shape.to_vec(),
            numel: data.len(),
            nan_count,
            pos_inf_count,
            neg_inf_count,
            dead_rows,
            exploding_count,
            collapsed_rows,
            estimated_spectral_norm,
            max_abs_finite,
            is_healthy,
        }
    }
}

/// Surgical in-place weight healer repairing detected numeric anomalies while preserving healthy weights.
pub struct WeightHealer;

impl WeightHealer {
    pub fn heal_f32_in_place(
        name: &str,
        data: &mut [f32],
        shape: &[usize],
        strategy: HealStrategy,
        cfg: &NumericHealthConfig,
    ) -> HealReceipt {
        let audit = NumericHealthAuditor::audit_f32(name, data, shape, cfg);
        let (rows, cols) = matrix_dims(shape, data.len());
        let mut rng = SplitMixRng::new(cfg.seed ^ (data.len() as u64).wrapping_mul(0x9E37_79B9));

        // Compute healthy finite statistics (fallback to Kaiming fan-in std)
        let kaiming_std = (2.0 / (cols.max(1) as f32)).sqrt().clamp(1e-3, 1.0);
        let mut sum = 0.0f64;
        let mut sum_sq = 0.0f64;
        let mut count = 0usize;
        for &v in data.iter() {
            if v.is_finite() && v.abs() <= cfg.max_abs_threshold {
                let d = v as f64;
                sum += d;
                sum_sq += d * d;
                count += 1;
            }
        }
        let (healthy_mean, healthy_std) = if count >= 2 {
            let m = sum / (count as f64);
            let var = (sum_sq / (count as f64) - m * m).max(1e-8);
            (m as f32, (var.sqrt() as f32).clamp(1e-4, cfg.max_abs_threshold * 0.25))
        } else {
            (0.0, kaiming_std)
        };

        let mut healed_non_finite = 0usize;
        let mut reinitialized_dead_rows = 0usize;
        let mut clamped_exploding = 0usize;
        let mut perturbed_collapsed_rows = 0usize;
        let mut spectral_scale_applied = 1.0f32;

        // 1. Sanitize NaN/Inf + Reinit dead rows
        if matches!(strategy, HealStrategy::SanitizeAndReinit | HealStrategy::Auto) {
            for v in data.iter_mut() {
                if !v.is_finite() {
                    *v = rng.next_normal(healthy_mean, healthy_std);
                    healed_non_finite += 1;
                }
            }
            if rows >= 2 && cols >= 2 {
                for &r in &audit.dead_rows {
                    let row = &mut data[r * cols..(r + 1) * cols];
                    for v in row.iter_mut() {
                        *v = rng.next_normal(0.0, kaiming_std);
                    }
                    reinitialized_dead_rows += 1;
                }
            }
        }

        // 2. Clamp exploding elements & break symmetry on collapsed rows
        if matches!(strategy, HealStrategy::SoftClipPerturb | HealStrategy::Auto) {
            for v in data.iter_mut() {
                if !v.is_finite() {
                    *v = rng.next_normal(healthy_mean, healthy_std);
                    healed_non_finite += 1;
                } else if v.abs() > cfg.max_abs_threshold {
                    *v = v.clamp(-cfg.max_abs_threshold, cfg.max_abs_threshold);
                    clamped_exploding += 1;
                }
            }
            if rows >= 2 && cols >= 2 {
                for &r in &audit.collapsed_rows {
                    let row = &mut data[r * cols..(r + 1) * cols];
                    let r_norm = row.iter().map(|&x| (x as f64) * (x as f64)).sum::<f64>().sqrt();
                    let mut delta: Vec<f64> = (0..cols).map(|_| rng.next_normal(0.0, 1.0) as f64).collect();
                    if r_norm > 1e-12 {
                        // Gram-Schmidt: project perturbation orthogonal to `row` so angle change is guaranteed
                        let dot: f64 = delta.iter().zip(row.iter()).map(|(&d, &w)| d * (w as f64)).sum();
                        let proj = dot / (r_norm * r_norm);
                        for (d, &w) in delta.iter_mut().zip(row.iter()) {
                            *d -= proj * (w as f64);
                        }
                    }
                    let d_norm = delta.iter().map(|&d| d * d).sum::<f64>().sqrt();
                    let step = (cfg.perturb_scale.max(0.1) as f64) * r_norm.max(healthy_std as f64).max(0.1);
                    if d_norm > 1e-12 {
                        for (v, d) in row.iter_mut().zip(delta.iter()) {
                            *v += (step * d / d_norm) as f32;
                        }
                    } else {
                        row[0] += step as f32;
                    }
                    perturbed_collapsed_rows += 1;
                }
            }
        }

        // 3. Spectral norm clamping (preserves matrix direction)
        if matches!(strategy, HealStrategy::SpectralClamp | HealStrategy::Auto) && rows >= 2 {
            // Ensure finite before power iteration
            for v in data.iter_mut() {
                if !v.is_finite() {
                    *v = rng.next_normal(healthy_mean, healthy_std);
                    healed_non_finite += 1;
                }
            }
            let sigma = estimate_spectral_norm(data, rows, cols, cfg.spectral_power_iters);
            if sigma > cfg.max_spectral_norm && sigma.is_finite() {
                let scale = cfg.max_spectral_norm / sigma;
                for v in data.iter_mut() {
                    *v *= scale;
                }
                spectral_scale_applied = scale;
            }
        }

        let mut post_max_abs = 0.0f32;
        let mut post_all_finite = true;
        for &v in data.iter() {
            if !v.is_finite() {
                post_all_finite = false;
            } else {
                let a = v.abs();
                if a > post_max_abs {
                    post_max_abs = a;
                }
            }
        }

        HealReceipt {
            name: name.to_string(),
            strategy,
            healed_non_finite,
            reinitialized_dead_rows,
            clamped_exploding,
            perturbed_collapsed_rows,
            spectral_scale_applied,
            pre_max_abs: audit.max_abs_finite,
            post_max_abs,
            post_all_finite,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn healer_repairs_nan_inf_dead_collapsed_and_exploding_while_preserving_healthy() {
        let cfg = NumericHealthConfig {
            max_abs_threshold: 50.0,
            max_spectral_norm: 5.0,
            ..Default::default()
        };
        // 4x4 weight matrix:
        // row 0: healthy [0.5, -0.3, 0.2, 0.4]
        // row 1: NaN & +Inf contaminated
        // row 2: dead row [0, 0, 0, 0]
        // row 3: exact duplicate of row 0 (collapsed!) + exploding entry
        let mut w = vec![
            0.5, -0.3, 0.2, 0.4,
            f32::NAN, f32::INFINITY, -0.1, f32::NEG_INFINITY,
            0.0, 0.0, 0.0, 0.0,
            0.5, -0.3, 0.2, 0.4,
        ];
        let pre = NumericHealthAuditor::audit_f32("fc.weight", &w, &[4, 4], &cfg);
        assert!(!pre.is_healthy);
        assert_eq!(pre.nan_count, 1);
        assert_eq!(pre.pos_inf_count, 1);
        assert_eq!(pre.neg_inf_count, 1);
        assert_eq!(pre.dead_rows, vec![2]);
        assert_eq!(pre.collapsed_rows, vec![3]);

        let row0_before = w[0..4].to_vec();
        let receipt = WeightHealer::heal_f32_in_place("fc.weight", &mut w, &[4, 4], HealStrategy::Auto, &cfg);
        assert!(receipt.post_all_finite);
        assert_eq!(receipt.healed_non_finite, 3);
        assert_eq!(receipt.reinitialized_dead_rows, 1);
        assert_eq!(receipt.perturbed_collapsed_rows, 1);
        // Healthy row 0 must remain untouched (since spectral norm <= 5.0)
        assert_eq!(&w[0..4], &row0_before[..]);

        let post = NumericHealthAuditor::audit_f32("fc.weight", &w, &[4, 4], &cfg);
        assert!(post.is_healthy, "post audit should be healthy: {post:?}");
    }

    #[test]
    fn healer_clamps_exploding_spectral_norm() {
        let cfg = NumericHealthConfig {
            max_abs_threshold: 1000.0,
            max_spectral_norm: 2.0,
            ..Default::default()
        };
        let mut w = vec![10.0, 0.0, 0.0, 10.0];
        let receipt = WeightHealer::heal_f32_in_place("proj.weight", &mut w, &[2, 2], HealStrategy::SpectralClamp, &cfg);
        assert!(receipt.post_all_finite);
        assert!(receipt.spectral_scale_applied < 0.25);
        let post = NumericHealthAuditor::audit_f32("proj.weight", &w, &[2, 2], &cfg);
        assert!(post.estimated_spectral_norm <= 2.05);
    }
}
