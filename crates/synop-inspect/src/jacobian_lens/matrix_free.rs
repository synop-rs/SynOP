use synop_dtype::{PhiloxRng, RngDomain};

use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::{InspectReport, SeverityLevel};

use super::numerics::{
    build_spectrum_report, compute_rank_ratio, next_standard_normal, orthonormalize_mgs2,
    safe_l2_norm, symmetric_jacobi_eigenvalues, validate_dims, validate_vector_slice,
};
use super::{
    DynamicalIsometryProfile, JacobianLens, JacobianSpectrumReport, LayerIsometryRecord,
    LayerJacobianSpec, SensitivityMap,
};

/// Dimension threshold below which [`JacobianLens::analyze_dynamical_isometry`] uses exact
/// Jacobian materialization + cyclic Jacobi SVD instead of matrix-free randomized estimation.
const EXACT_AUTO_MIN_DIM_THRESHOLD: usize = 32;

/// Subspace oversampling vectors added to `top_k` in matrix-free subspace iteration.
const SUBSPACE_OVERSAMPLING: usize = 2;

impl JacobianLens {
    /// Matrix-free spectral analysis using:
    /// 1. Deterministic `PhiloxRng` Rademacher ($\pm 1$) Hutchinson estimator for $\|J\|_F^2$.
    /// 2. Orthonormalized subspace iteration (two-pass Modified Gram-Schmidt + Rayleigh-Ritz)
    ///    on $J^T J$ via JVP+VJP extracting the top-$k$ singular values in
    ///    $O(k \cdot \text{power\_iters})$ JVP/VJP calls and $O(k(m + n))$ memory.
    pub fn analyze_matrix_free<FJ, FV>(
        &self,
        in_dim: usize,
        out_dim: usize,
        mut jvp_fn: FJ,
        mut vjp_fn: FV,
    ) -> InspectResult<JacobianSpectrumReport>
    where
        FJ: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
        FV: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        validate_dims(out_dim, in_dim)?;
        self.config.validate()?;

        let root_rng = PhiloxRng::from_seed(self.config.seed, RngDomain::SKETCH_LINALG);
        let mut hutch_rng = root_rng.fork(0x4855_5443_4801);
        let mut sub_rng = root_rng.fork(0x5355_4253_5002);

        // 1. Deterministic Rademacher Hutchinson Frobenius estimator: E[||J v||_2^2] = ||J||_F^2
        let mut probe = vec![0.0f64; in_dim];
        let mut fro_sq_acc = 0.0f64;
        for _ in 0..self.config.hutchinson_probes {
            for entry in &mut probe {
                *entry = hutch_rng.next_rademacher_f64();
            }
            let y = jvp_fn(&probe)?;
            validate_vector_slice(&y, out_dim, "jvp_fn Hutchinson output")?;
            let y_norm = safe_l2_norm(&y);
            let y_sq = y_norm * y_norm;
            if !y_sq.is_finite() {
                return Err(InspectError::InvalidArgument(
                    "Hutchinson probe norm squared overflowed f64",
                ));
            }
            fro_sq_acc += y_sq;
        }
        let frobenius_norm_sq = fro_sq_acc / (self.config.hutchinson_probes as f64);
        if !frobenius_norm_sq.is_finite() {
            return Err(InspectError::InvalidArgument(
                "Hutchinson Frobenius norm squared is non-finite",
            ));
        }

        // 2. Orthonormalized subspace iteration on J^T J with Rayleigh-Ritz extraction
        let min_dim = in_dim.min(out_dim);
        let target_k = self.config.top_k.min(min_dim);
        let sub_dim = target_k
            .saturating_add(SUBSPACE_OVERSAMPLING)
            .min(min_dim);

        let mut q_basis: Vec<Vec<f64>> = Vec::with_capacity(sub_dim);
        for _ in 0..sub_dim {
            let mut v = Vec::with_capacity(in_dim);
            for _ in 0..in_dim {
                v.push(next_standard_normal(&mut sub_rng));
            }
            q_basis.push(v);
        }
        orthonormalize_mgs2(&mut q_basis, &mut sub_rng);

        for _ in 0..self.config.power_iters {
            let mut next_q: Vec<(f64, Vec<f64>)> = Vec::with_capacity(sub_dim);
            for col in &q_basis {
                let jv = jvp_fn(col)?;
                validate_vector_slice(&jv, out_dim, "jvp_fn subspace output")?;
                let jt_jv = vjp_fn(&jv)?;
                validate_vector_slice(&jt_jv, in_dim, "vjp_fn subspace output")?;
                let col_norm = safe_l2_norm(&jt_jv);
                next_q.push((col_norm, jt_jv));
            }
            // Place dominant directions first before Gram-Schmidt to improve deflation stability.
            next_q.sort_by(|a, b| b.0.total_cmp(&a.0));
            q_basis = next_q.into_iter().map(|(_, v)| v).collect();
            orthonormalize_mgs2(&mut q_basis, &mut sub_rng);
        }

        // 3. Rayleigh-Ritz projection: Y = J Q (out_dim × sub_dim), H = Y^T Y (sub_dim × sub_dim)
        let mut y_cols: Vec<Vec<f64>> = Vec::with_capacity(sub_dim);
        let mut y_max_abs = 0.0f64;
        for col in &q_basis {
            let y = jvp_fn(col)?;
            validate_vector_slice(&y, out_dim, "jvp_fn Rayleigh-Ritz output")?;
            for &val in &y {
                let a = val.abs();
                if a > y_max_abs {
                    y_max_abs = a;
                }
            }
            y_cols.push(y);
        }

        let singular_values = if y_max_abs == 0.0 {
            vec![0.0f64; target_k]
        } else {
            let inv_scale = 1.0 / y_max_abs;
            let mut h_gram = vec![0.0f64; sub_dim * sub_dim];
            for a in 0..sub_dim {
                for b in a..sub_dim {
                    let mut sum = 0.0f64;
                    for (&ya, &yb) in y_cols[a].iter().zip(y_cols[b].iter()) {
                        sum += (ya * inv_scale) * (yb * inv_scale);
                    }
                    h_gram[a * sub_dim + b] = sum;
                    h_gram[b * sub_dim + a] = sum;
                }
            }
            let eigs = symmetric_jacobi_eigenvalues(&mut h_gram, sub_dim)?;
            let mut svs: Vec<f64> = eigs
                .into_iter()
                .map(|lam| lam.max(0.0).sqrt() * y_max_abs)
                .collect();
            svs.sort_by(|a, b| b.total_cmp(a));
            svs.truncate(target_k);
            svs
        };

        Ok(build_spectrum_report(
            in_dim,
            out_dim,
            singular_values,
            frobenius_norm_sq,
            false,
        ))
    }

    /// Profiles dynamical isometry across an ordered stack of layers.
    ///
    /// Automatically selects exact Jacobian materialization + Jacobi SVD when
    /// `in_dim.min(out_dim) <= 32` (choosing forward JVP when `in_dim <= out_dim` or reverse VJP
    /// when `out_dim < in_dim`), and switches to [`Self::analyze_matrix_free`] for larger layers.
    pub fn analyze_dynamical_isometry(
        &self,
        layers: &[LayerJacobianSpec<'_>],
    ) -> InspectResult<DynamicalIsometryProfile> {
        self.config.validate()?;

        let mut records = Vec::with_capacity(layers.len());
        let mut cumulative_log_gain = 0.0f64;

        let mut worst_vanishing: Option<(usize, f64, f64)> = None;
        let mut worst_exploding: Option<(usize, f64)> = None;
        let mut worst_rank_collapse: Option<(usize, f64)> = None;

        for (layer_index, &(layer_name, in_dim, out_dim, jvp_fn, vjp_fn)) in
            layers.iter().enumerate()
        {
            validate_dims(out_dim, in_dim)?;

            let report = if in_dim.min(out_dim) <= EXACT_AUTO_MIN_DIM_THRESHOLD {
                let jac = if in_dim <= out_dim {
                    Self::exact_jacobian_from_jvp(in_dim, out_dim, jvp_fn)?
                } else {
                    Self::exact_jacobian_from_vjp(in_dim, out_dim, vjp_fn)?
                };
                Self::analyze_exact_matrix(&jac, out_dim, in_dim)?
            } else {
                self.analyze_matrix_free(in_dim, out_dim, jvp_fn, vjp_fn)?
            };

            let log_sigma_max = if report.sigma_max > 0.0 {
                report.sigma_max.ln()
            } else {
                f64::NEG_INFINITY
            };
            cumulative_log_gain += log_sigma_max;

            if self.is_vanishing(&report) {
                let replace = match worst_vanishing {
                    None => true,
                    Some((_, best_chi1, best_sigma)) => {
                        match report.mean_squared_gain_chi1.total_cmp(&best_chi1) {
                            core::cmp::Ordering::Less => true,
                            core::cmp::Ordering::Equal => {
                                report.sigma_max.total_cmp(&best_sigma)
                                    == core::cmp::Ordering::Less
                            }
                            core::cmp::Ordering::Greater => false,
                        }
                    }
                };
                if replace {
                    worst_vanishing =
                        Some((layer_index, report.mean_squared_gain_chi1, report.sigma_max));
                }
            }

            if self.is_exploding(&report) {
                let replace = match worst_exploding {
                    None => true,
                    Some((_, best_sigma)) => {
                        report.sigma_max.total_cmp(&best_sigma) == core::cmp::Ordering::Greater
                    }
                };
                if replace {
                    worst_exploding = Some((layer_index, report.sigma_max));
                }
            }

            let rank_ratio = compute_rank_ratio(report.stable_rank, in_dim, out_dim);
            if rank_ratio < self.config.rank_collapse_ratio {
                let replace = match worst_rank_collapse {
                    None => true,
                    Some((_, best_ratio)) => {
                        rank_ratio.total_cmp(&best_ratio) == core::cmp::Ordering::Less
                    }
                };
                if replace {
                    worst_rank_collapse = Some((layer_index, rank_ratio));
                }
            }

            records.push(LayerIsometryRecord {
                layer_index,
                layer_name: layer_name.to_owned(),
                in_dim,
                out_dim,
                sigma_max: report.sigma_max,
                sigma_min: report.sigma_min,
                condition_number: report.condition_number,
                mean_squared_gain_chi1: report.mean_squared_gain_chi1,
                stable_rank: report.stable_rank,
                log_sigma_max,
                cumulative_log_gain,
            });
        }

        Ok(DynamicalIsometryProfile {
            layers: records,
            total_log_gain: cumulative_log_gain,
            worst_vanishing_layer: worst_vanishing.map(|(idx, _, _)| idx),
            worst_exploding_layer: worst_exploding.map(|(idx, _)| idx),
            worst_rank_collapse_layer: worst_rank_collapse.map(|(idx, _)| idx),
        })
    }

    /// Computes per-input column $L_2$ sensitivities, per-output row $L_2$ sensitivities, and
    /// the top-`top_k` most influential input coordinates from a row-major `out_dim × in_dim`
    /// Jacobian matrix.
    pub fn sensitivity_from_matrix(
        jac_row_major: &[f64],
        out_dim: usize,
        in_dim: usize,
        top_k: usize,
    ) -> InspectResult<SensitivityMap> {
        let total = validate_dims(out_dim, in_dim)?;
        if jac_row_major.len() != total {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "Jacobian slice length {} does not match out_dim({out_dim}) * in_dim({in_dim}) = {total}",
                jac_row_major.len()
            )));
        }
        if jac_row_major.iter().any(|v| !v.is_finite()) {
            return Err(InspectError::InvalidArgument(
                "Jacobian matrix contains non-finite value (NaN or Inf)",
            ));
        }

        let mut output_l2_sensitivities = Vec::with_capacity(out_dim);
        for i in 0..out_dim {
            let row = &jac_row_major[i * in_dim..(i + 1) * in_dim];
            output_l2_sensitivities.push(safe_l2_norm(row));
        }

        let mut input_l2_sensitivities = Vec::with_capacity(in_dim);
        let mut col_buf = vec![0.0f64; out_dim];
        for j in 0..in_dim {
            for (i, slot) in col_buf.iter_mut().enumerate() {
                *slot = jac_row_major[i * in_dim + j];
            }
            input_l2_sensitivities.push(safe_l2_norm(&col_buf));
        }

        let mut ranked: Vec<(usize, f64)> = input_l2_sensitivities
            .iter()
            .copied()
            .enumerate()
            .collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        ranked.truncate(top_k.min(in_dim));

        Ok(SensitivityMap {
            in_dim,
            out_dim,
            input_l2_sensitivities,
            output_l2_sensitivities,
            top_influential_inputs: ranked,
        })
    }

    /// Evaluates a [`JacobianSpectrumReport`] against configured thresholds and appends
    /// structured `Critical` / `Warn` / `Info` diagnostic findings to `out`.
    pub fn append_findings(
        &self,
        path_id: u32,
        layer_name: &str,
        report: &JacobianSpectrumReport,
        out: &mut InspectReport,
    ) {
        let has_non_finite = !report.sigma_max.is_finite()
            || !report.sigma_min.is_finite()
            || !report.frobenius_norm_sq.is_finite()
            || !report.frobenius_norm.is_finite()
            || !report.mean_squared_gain_chi1.is_finite()
            || !report.stable_rank.is_finite()
            || !report.effective_rank.is_finite()
            || report.condition_number.is_nan()
            || report.singular_values.iter().any(|v| !v.is_finite());

        if has_non_finite {
            out.push_finding(
                SeverityLevel::Critical,
                "jacobian_non_finite",
                path_id,
                format!(
                    "layer '{layer_name}' ({}x{}): non-finite Jacobian spectrum detected (sigma_max={}, fro={}, chi1={})",
                    report.out_dim,
                    report.in_dim,
                    report.sigma_max,
                    report.frobenius_norm,
                    report.mean_squared_gain_chi1
                ),
            );
            return;
        }

        let mut flagged = false;

        if self.is_vanishing(report) {
            flagged = true;
            let severity = if report.sigma_max < self.config.vanishing_threshold
                || report.mean_squared_gain_chi1 < self.config.vanishing_threshold * 0.5
            {
                SeverityLevel::Critical
            } else {
                SeverityLevel::Warn
            };
            out.push_finding(
                severity,
                "jacobian_vanishing",
                path_id,
                format!(
                    "layer '{layer_name}' ({}x{}): vanishing Jacobian gain (sigma_max={:.3e}, chi1={:.3e}, threshold={:.3e})",
                    report.out_dim,
                    report.in_dim,
                    report.sigma_max,
                    report.mean_squared_gain_chi1,
                    self.config.vanishing_threshold
                ),
            );
        }

        if self.is_exploding(report) {
            flagged = true;
            out.push_finding(
                SeverityLevel::Critical,
                "jacobian_exploding",
                path_id,
                format!(
                    "layer '{layer_name}' ({}x{}): exploding Jacobian gain (sigma_max={:.3e}, chi1={:.3e}, threshold={:.3e})",
                    report.out_dim,
                    report.in_dim,
                    report.sigma_max,
                    report.mean_squared_gain_chi1,
                    self.config.exploding_threshold
                ),
            );
        }

        if report.condition_number > self.config.ill_conditioned_threshold {
            flagged = true;
            let severity = if !report.condition_number.is_finite() {
                SeverityLevel::Critical
            } else {
                SeverityLevel::Warn
            };
            out.push_finding(
                severity,
                "jacobian_ill_conditioned",
                path_id,
                format!(
                    "layer '{layer_name}' ({}x{}): ill-conditioned Jacobian (kappa={:.3e}, sigma_max={:.3e}, sigma_min={:.3e}, threshold={:.3e})",
                    report.out_dim,
                    report.in_dim,
                    report.condition_number,
                    report.sigma_max,
                    report.sigma_min,
                    self.config.ill_conditioned_threshold
                ),
            );
        }

        let rank_ratio = compute_rank_ratio(report.stable_rank, report.in_dim, report.out_dim);
        if rank_ratio < self.config.rank_collapse_ratio {
            flagged = true;
            out.push_finding(
                SeverityLevel::Warn,
                "jacobian_rank_collapse",
                path_id,
                format!(
                    "layer '{layer_name}' ({}x{}): rank collapse detected (stable_rank={:.3}, effective_rank={:.3}, ratio={:.3} < {:.3})",
                    report.out_dim,
                    report.in_dim,
                    report.stable_rank,
                    report.effective_rank,
                    rank_ratio,
                    self.config.rank_collapse_ratio
                ),
            );
        }

        if !flagged {
            out.push_finding(
                SeverityLevel::Info,
                "jacobian_healthy",
                path_id,
                format!(
                    "layer '{layer_name}' ({}x{}): healthy Jacobian spectrum (sigma_max={:.3e}, chi1={:.3e}, stable_rank={:.2}, kappa={:.2})",
                    report.out_dim,
                    report.in_dim,
                    report.sigma_max,
                    report.mean_squared_gain_chi1,
                    report.stable_rank,
                    report.condition_number
                ),
            );
        }
    }

    /// Evaluates every layer in a [`DynamicalIsometryProfile`] and appends corresponding
    /// findings to `out` using `base_path_id + layer_index`.
    pub fn append_profile_findings(
        &self,
        base_path_id: u32,
        profile: &DynamicalIsometryProfile,
        out: &mut InspectReport,
    ) {
        for rec in &profile.layers {
            let path_id = base_path_id.saturating_add(rec.layer_index as u32);
            let synthetic = JacobianSpectrumReport {
                in_dim: rec.in_dim,
                out_dim: rec.out_dim,
                singular_values: vec![rec.sigma_max, rec.sigma_min],
                sigma_max: rec.sigma_max,
                sigma_min: rec.sigma_min,
                condition_number: rec.condition_number,
                frobenius_norm_sq: rec.mean_squared_gain_chi1 * (rec.in_dim as f64),
                frobenius_norm: (rec.mean_squared_gain_chi1 * (rec.in_dim as f64))
                    .max(0.0)
                    .sqrt(),
                mean_squared_gain_chi1: rec.mean_squared_gain_chi1,
                stable_rank: rec.stable_rank,
                effective_rank: rec.stable_rank,
                is_exact: rec.in_dim.min(rec.out_dim) <= EXACT_AUTO_MIN_DIM_THRESHOLD,
            };
            self.append_findings(path_id, &rec.layer_name, &synthetic, out);
        }
    }

    #[inline]
    fn is_vanishing(&self, report: &JacobianSpectrumReport) -> bool {
        report.sigma_max < self.config.vanishing_threshold
            || report.mean_squared_gain_chi1 < self.config.vanishing_threshold
    }

    #[inline]
    fn is_exploding(&self, report: &JacobianSpectrumReport) -> bool {
        report.sigma_max > self.config.exploding_threshold
    }
}
