//! Precision numeric anomaly auditing (`WeightAuditor`) and deterministic weight editing
//! (`WeightEditor`) for `synop-inspect`.
//!
//! Pure safe Rust (`#![forbid(unsafe_code)]`, zero external crates). Separates read-only forensic
//! auditing (exact coordinates of NaN/Inf, dead rows, exploding values/spectral norm, collapsed
//! rows) from explicit, receipt-tracked deterministic weight edits.

#![forbid(unsafe_code)]

use core::f32::consts::PI;

/// Thresholds governing numeric auditing and deterministic weight edits.
#[derive(Debug, Clone, Copy)]
pub struct WeightAuditConfig {
    pub dead_row_eps: f32,
    pub max_abs_threshold: f32,
    pub max_spectral_norm: f32,
    pub collapse_cos_threshold: f32,
    pub spectral_power_iters: usize,
    pub max_reported_indices: usize,
}

impl Default for WeightAuditConfig {
    fn default() -> Self {
        Self {
            dead_row_eps: 1e-7,
            max_abs_threshold: 100.0,
            max_spectral_norm: 10.0,
            collapse_cos_threshold: 0.9995,
            spectral_power_iters: 10,
            max_reported_indices: 64,
        }
    }
}

/// Exact coordinate-level diagnostic report for a single parameter tensor.
#[derive(Debug, Clone)]
pub struct TensorAuditReport {
    pub name: String,
    pub shape: Vec<usize>,
    pub numel: usize,
    pub nan_count: usize,
    pub pos_inf_count: usize,
    pub neg_inf_count: usize,
    pub nan_indices: Vec<usize>,
    pub inf_indices: Vec<usize>,
    pub dead_rows: Vec<usize>,
    pub exploding_count: usize,
    pub exploding_indices: Vec<usize>,
    pub collapsed_rows: Vec<usize>,
    pub estimated_spectral_norm: f32,
    pub max_abs_finite: f32,
    pub is_clean: bool,
}

/// Deterministic audit trail returned by every `WeightEditor` operation.
#[derive(Debug, Clone)]
pub struct WeightEditReceipt {
    pub name: String,
    pub operation: String,
    pub modified_elements: usize,
    pub pre_max_abs: f32,
    pub post_max_abs: f32,
    pub max_delta: f32,
    pub post_all_finite: bool,
}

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
        ((self.next_u64() >> 40) as f32 / ((1u32 << 24) as f32)).clamp(1e-7, 1.0 - 1e-7)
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
    let mut u = vec![1.0 / (rows as f64).sqrt(); rows];
    let mut v = vec![0.0f64; cols];
    let mut sigma = 0.0f64;
    for _ in 0..iters.max(1) {
        v.fill(0.0);
        for r in 0..rows {
            let ur = u[r];
            let row = &data[r * cols..(r + 1) * cols];
            for c in 0..cols {
                if row[c].is_finite() {
                    v[c] += ur * (row[c] as f64);
                }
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
                if row[c].is_finite() {
                    acc += (row[c] as f64) * v[c];
                }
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

fn max_abs_and_finite(data: &[f32]) -> (f32, bool) {
    let mut max_abs = 0.0f32;
    let mut all_finite = true;
    for &v in data {
        if !v.is_finite() {
            all_finite = false;
        } else {
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }
    }
    (max_abs, all_finite)
}

/// Read-only forensic auditor reporting exact anomaly coordinates and spectral metrics.
pub struct WeightAuditor;

impl WeightAuditor {
    pub fn audit_f32(
        name: &str,
        data: &[f32],
        shape: &[usize],
        cfg: &WeightAuditConfig,
    ) -> TensorAuditReport {
        let mut nan_count = 0usize;
        let mut pos_inf_count = 0usize;
        let mut neg_inf_count = 0usize;
        let mut nan_indices = Vec::new();
        let mut inf_indices = Vec::new();
        let mut exploding_count = 0usize;
        let mut exploding_indices = Vec::new();
        let mut max_abs_finite = 0.0f32;

        for (idx, &v) in data.iter().enumerate() {
            if v.is_nan() {
                nan_count += 1;
                if nan_indices.len() < cfg.max_reported_indices {
                    nan_indices.push(idx);
                }
            } else if v.is_infinite() {
                if v.is_sign_positive() {
                    pos_inf_count += 1;
                } else {
                    neg_inf_count += 1;
                }
                if inf_indices.len() < cfg.max_reported_indices {
                    inf_indices.push(idx);
                }
            } else {
                let a = v.abs();
                if a > max_abs_finite {
                    max_abs_finite = a;
                }
                if a > cfg.max_abs_threshold {
                    exploding_count += 1;
                    if exploding_indices.len() < cfg.max_reported_indices {
                        exploding_indices.push(idx);
                    }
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
                    if dot / (row_norms[i] * row_norms[j]) > cfg.collapse_cos_threshold as f64 {
                        marked[j] = true;
                        collapsed_rows.push(j);
                    }
                }
            }
        }

        let estimated_spectral_norm =
            estimate_spectral_norm(data, rows, cols, cfg.spectral_power_iters);
        let spectral_bad = rows >= 2 && estimated_spectral_norm > cfg.max_spectral_norm;
        let is_clean = nan_count == 0
            && pos_inf_count == 0
            && neg_inf_count == 0
            && exploding_count == 0
            && dead_rows.is_empty()
            && collapsed_rows.is_empty()
            && !spectral_bad;

        TensorAuditReport {
            name: name.to_string(),
            shape: shape.to_vec(),
            numel: data.len(),
            nan_count,
            pos_inf_count,
            neg_inf_count,
            nan_indices,
            inf_indices,
            dead_rows,
            exploding_count,
            exploding_indices,
            collapsed_rows,
            estimated_spectral_norm,
            max_abs_finite,
            is_clean,
        }
    }
}

/// Explicit, deterministic weight editor returning a verifiable [`WeightEditReceipt`] for every edit.
pub struct WeightEditor;

impl WeightEditor {
    /// Overwrites explicitly indexed elements with caller-supplied values.
    pub fn patch_indices_f32(
        name: &str,
        data: &mut [f32],
        indices: &[usize],
        values: &[f32],
    ) -> WeightEditReceipt {
        let (pre_max_abs, _) = max_abs_and_finite(data);
        let mut modified = 0usize;
        let mut max_delta = 0.0f32;
        for (&idx, &val) in indices.iter().zip(values.iter()) {
            if idx < data.len() {
                let prev = data[idx];
                data[idx] = val;
                if prev.is_finite() && val.is_finite() {
                    let d = (val - prev).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                }
                modified += 1;
            }
        }
        let (post_max_abs, post_all_finite) = max_abs_and_finite(data);
        WeightEditReceipt {
            name: name.to_string(),
            operation: "patch_indices".to_string(),
            modified_elements: modified,
            pre_max_abs,
            post_max_abs,
            max_delta,
            post_all_finite,
        }
    }

    /// Reinitializes only the explicitly specified rows using deterministic Gaussian draws with `std`.
    pub fn reinit_rows_f32(
        name: &str,
        data: &mut [f32],
        shape: &[usize],
        rows_to_init: &[usize],
        std: f32,
        seed: u64,
    ) -> WeightEditReceipt {
        let (pre_max_abs, _) = max_abs_and_finite(data);
        let (rows, cols) = matrix_dims(shape, data.len());
        let mut rng = SplitMixRng::new(seed);
        let mut modified = 0usize;
        let mut max_delta = 0.0f32;
        for &r in rows_to_init {
            if r < rows {
                let row = &mut data[r * cols..(r + 1) * cols];
                for v in row.iter_mut() {
                    let prev = *v;
                    let nxt = rng.next_normal(0.0, std);
                    *v = nxt;
                    if prev.is_finite() {
                        let d = (nxt - prev).abs();
                        if d > max_delta {
                            max_delta = d;
                        }
                    }
                    modified += 1;
                }
            }
        }
        let (post_max_abs, post_all_finite) = max_abs_and_finite(data);
        WeightEditReceipt {
            name: name.to_string(),
            operation: "reinit_rows".to_string(),
            modified_elements: modified,
            pre_max_abs,
            post_max_abs,
            max_delta,
            post_all_finite,
        }
    }

    /// Scales a 2D+ weight matrix uniformly so its estimated spectral norm is at most `max_sigma`.
    pub fn rescale_spectral_f32(
        name: &str,
        data: &mut [f32],
        shape: &[usize],
        max_sigma: f32,
        iters: usize,
    ) -> WeightEditReceipt {
        let (pre_max_abs, _) = max_abs_and_finite(data);
        let (rows, cols) = matrix_dims(shape, data.len());
        let sigma = estimate_spectral_norm(data, rows, cols, iters);
        let mut modified = 0usize;
        let mut max_delta = 0.0f32;
        if sigma > max_sigma && sigma.is_finite() && max_sigma > 0.0 {
            let scale = max_sigma / sigma;
            for v in data.iter_mut() {
                if v.is_finite() {
                    let prev = *v;
                    *v = prev * scale;
                    let d = (*v - prev).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                    modified += 1;
                }
            }
        }
        let (post_max_abs, post_all_finite) = max_abs_and_finite(data);
        WeightEditReceipt {
            name: name.to_string(),
            operation: "rescale_spectral".to_string(),
            modified_elements: modified,
            pre_max_abs,
            post_max_abs,
            max_delta,
            post_all_finite,
        }
    }

    /// Projects out unit direction `u` from input space of `W`: `W <- W (I - u u^T)`.
    pub fn project_out_direction_f32(
        name: &str,
        data: &mut [f32],
        shape: &[usize],
        direction: &[f32],
    ) -> WeightEditReceipt {
        let (pre_max_abs, _) = max_abs_and_finite(data);
        let (rows, cols) = matrix_dims(shape, data.len());
        let d_norm = direction
            .iter()
            .map(|&x| (x as f64) * (x as f64))
            .sum::<f64>()
            .sqrt();
        let mut modified = 0usize;
        let mut max_delta = 0.0f32;
        if direction.len() == cols && d_norm > 1e-12 {
            let u: Vec<f64> = direction.iter().map(|&x| (x as f64) / d_norm).collect();
            for r in 0..rows {
                let row = &mut data[r * cols..(r + 1) * cols];
                let dot: f64 = row
                    .iter()
                    .zip(u.iter())
                    .map(|(&w, &ui)| (w as f64) * ui)
                    .sum();
                for (w, &ui) in row.iter_mut().zip(u.iter()) {
                    let prev = *w;
                    let nxt = ((prev as f64) - dot * ui) as f32;
                    *w = nxt;
                    let d = (nxt - prev).abs();
                    if d > max_delta {
                        max_delta = d;
                    }
                    modified += 1;
                }
            }
        }
        let (post_max_abs, post_all_finite) = max_abs_and_finite(data);
        WeightEditReceipt {
            name: name.to_string(),
            operation: "project_out_direction".to_string(),
            modified_elements: modified,
            pre_max_abs,
            post_max_abs,
            max_delta,
            post_all_finite,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn auditor_reports_exact_coordinates_and_editor_modifies_deterministically() {
        let cfg = WeightAuditConfig {
            max_abs_threshold: 50.0,
            max_spectral_norm: 5.0,
            ..Default::default()
        };
        let mut w = vec![
            0.5, -0.3, 0.2, 0.4,
            f32::NAN, f32::INFINITY, -0.1, 0.2,
            0.0, 0.0, 0.0, 0.0,
            0.5, -0.3, 0.2, 0.4,
        ];
        let audit = WeightAuditor::audit_f32("fc.weight", &w, &[4, 4], &cfg);
        assert!(!audit.is_clean);
        assert_eq!(audit.nan_indices, vec![4]);
        assert_eq!(audit.inf_indices, vec![5]);
        assert_eq!(audit.dead_rows, vec![2]);
        assert_eq!(audit.collapsed_rows, vec![3]);

        // 1. Explicitly patch detected non-finite coordinates
        let r1 = WeightEditor::patch_indices_f32("fc.weight", &mut w, &[4, 5], &[0.1, -0.2]);
        assert!(r1.post_all_finite);
        assert_eq!(r1.modified_elements, 2);

        // 2. Explicitly reinit dead & collapsed rows
        let r2 = WeightEditor::reinit_rows_f32("fc.weight", &mut w, &[4, 4], &[2, 3], 0.5, 42);
        assert_eq!(r2.modified_elements, 8);
        let post = WeightAuditor::audit_f32("fc.weight", &w, &[4, 4], &cfg);
        assert!(post.is_clean, "expected clean after explicit edits: {post:?}");
    }

    #[test]
    fn editor_project_out_direction_nullifies_exact_component() {
        let mut w = vec![3.0, 4.0, 1.0, 2.0];
        let dir = [1.0, 0.0];
        let receipt = WeightEditor::project_out_direction_f32("proj.weight", &mut w, &[2, 2], &dir);
        assert!(receipt.post_all_finite);
        // Column 0 should be zeroed while column 1 stays untouched
        assert!(w[0].abs() < 1e-6 && (w[1] - 4.0).abs() < 1e-6);
        assert!(w[2].abs() < 1e-6 && (w[3] - 2.0).abs() < 1e-6);
    }
}
