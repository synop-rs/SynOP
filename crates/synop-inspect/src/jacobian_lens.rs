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

use synop_dtype::{PhiloxRng, RngDomain};

use crate::session::{InspectError, InspectResult};
use crate::telemetry_reports::{InspectReport, SeverityLevel};

/// Dimension threshold below which [`JacobianLens::analyze_dynamical_isometry`] uses exact
/// Jacobian materialization + cyclic Jacobi SVD instead of matrix-free randomized estimation.
const EXACT_AUTO_MIN_DIM_THRESHOLD: usize = 32;

/// Maximum cyclic Jacobi sweeps before terminating (typically converges in 6–12 sweeps).
const JACOBI_MAX_SWEEPS: usize = 128;

/// Subspace oversampling vectors added to `top_k` in matrix-free subspace iteration.
const SUBSPACE_OVERSAMPLING: usize = 2;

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

impl JacobianLens {
    /// Creates a new [`JacobianLens`] after validating `config`.
    pub fn new(config: JacobianLensConfig) -> InspectResult<Self> {
        config.validate()?;
        Ok(Self { config })
    }

    /// Returns the active [`JacobianLensConfig`].
    #[inline]
    pub const fn config(&self) -> &JacobianLensConfig {
        &self.config
    }

    /// Materializes the exact row-major `out_dim × in_dim` Jacobian by probing `jvp_fn` with
    /// each standard input basis vector $e_j \in \mathbb{R}^{\text{in\_dim}}$.
    pub fn exact_jacobian_from_jvp<F>(
        in_dim: usize,
        out_dim: usize,
        mut jvp_fn: F,
    ) -> InspectResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        let total = validate_dims(out_dim, in_dim)?;
        let mut jac = vec![0.0f64; total];
        let mut basis = vec![0.0f64; in_dim];

        for j in 0..in_dim {
            basis[j] = 1.0;
            let col = jvp_fn(&basis)?;
            basis[j] = 0.0;

            validate_vector_slice(&col, out_dim, "jvp_fn output")?;
            for (i, &val) in col.iter().enumerate() {
                jac[i * in_dim + j] = val;
            }
        }
        Ok(jac)
    }

    /// Materializes the exact row-major `out_dim × in_dim` Jacobian by probing `vjp_fn` with
    /// each standard output basis vector $e_i \in \mathbb{R}^{\text{out\_dim}}$.
    pub fn exact_jacobian_from_vjp<F>(
        in_dim: usize,
        out_dim: usize,
        mut vjp_fn: F,
    ) -> InspectResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        let total = validate_dims(out_dim, in_dim)?;
        let mut jac = vec![0.0f64; total];
        let mut basis = vec![0.0f64; out_dim];

        for i in 0..out_dim {
            basis[i] = 1.0;
            let row = vjp_fn(&basis)?;
            basis[i] = 0.0;

            validate_vector_slice(&row, in_dim, "vjp_fn output")?;
            let dst = &mut jac[i * in_dim..(i + 1) * in_dim];
            dst.copy_from_slice(&row);
        }
        Ok(jac)
    }

    /// Estimates the exact row-major `out_dim × in_dim` Jacobian via 2nd-order central finite
    /// differences: $J_{i,j} = (f_i(x + h e_j) - f_i(x - h e_j)) / (2h)$.
    pub fn exact_jacobian_from_fd<F>(x: &[f64], h: f64, mut f: F) -> InspectResult<Vec<f64>>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        if x.is_empty() {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd requires non-empty input x",
            ));
        }
        if !h.is_finite() || h <= 0.0 {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd requires finite step h > 0",
            ));
        }
        if x.iter().any(|v| !v.is_finite()) {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd input x contains non-finite values",
            ));
        }

        let in_dim = x.len();
        let inv_2h = 1.0 / (2.0 * h);
        if !inv_2h.is_finite() {
            return Err(InspectError::InvalidArgument(
                "exact_jacobian_from_fd step h underflows 1/(2h)",
            ));
        }

        let mut x_pert = x.to_vec();
        let mut out_dim: Option<usize> = None;
        let mut jac: Vec<f64> = Vec::new();

        for j in 0..in_dim {
            let orig = x[j];
            x_pert[j] = orig + h;
            let y_plus = f(&x_pert)?;
            x_pert[j] = orig - h;
            let y_minus = f(&x_pert)?;
            x_pert[j] = orig;

            if y_plus.is_empty() {
                return Err(InspectError::InvalidArgument(
                    "exact_jacobian_from_fd callback returned empty output",
                ));
            }
            if y_plus.len() != y_minus.len() {
                return Err(InspectError::InvalidArgumentDetail(format!(
                    "exact_jacobian_from_fd output length mismatch: plus={} minus={}",
                    y_plus.len(),
                    y_minus.len()
                )));
            }

            let m = match out_dim {
                Some(existing) => {
                    if y_plus.len() != existing {
                        return Err(InspectError::InvalidArgumentDetail(format!(
                            "exact_jacobian_from_fd output length changed from {existing} to {}",
                            y_plus.len()
                        )));
                    }
                    existing
                }
                None => {
                    let m = y_plus.len();
                    let total = validate_dims(m, in_dim)?;
                    jac = vec![0.0f64; total];
                    out_dim = Some(m);
                    m
                }
            };

            validate_vector_slice(&y_plus, m, "finite-diff f(x+h)")?;
            validate_vector_slice(&y_minus, m, "finite-diff f(x-h)")?;

            for i in 0..m {
                let deriv = (y_plus[i] - y_minus[i]) * inv_2h;
                if !deriv.is_finite() {
                    return Err(InspectError::InvalidArgument(
                        "exact_jacobian_from_fd produced non-finite derivative",
                    ));
                }
                jac[i * in_dim + j] = deriv;
            }
        }

        Ok(jac)
    }

    /// Computes exact singular values and spectral diagnostics of a row-major `out_dim × in_dim`
    /// Jacobian using a pure-Rust `f64` cyclic Jacobi eigensolver on the smaller Gram matrix
    /// ($J^T J$ if `in_dim <= out_dim`, else $J J^T$).
    pub fn analyze_exact_matrix(
        jac_row_major: &[f64],
        out_dim: usize,
        in_dim: usize,
    ) -> InspectResult<JacobianSpectrumReport> {
        let total = validate_dims(out_dim, in_dim)?;
        if jac_row_major.len() != total {
            return Err(InspectError::InvalidArgumentDetail(format!(
                "Jacobian slice length {} does not match out_dim({out_dim}) * in_dim({in_dim}) = {total}",
                jac_row_major.len()
            )));
        }

        let mut max_abs = 0.0f64;
        for &v in jac_row_major {
            if !v.is_finite() {
                return Err(InspectError::InvalidArgument(
                    "Jacobian matrix contains non-finite value (NaN or Inf)",
                ));
            }
            let a = v.abs();
            if a > max_abs {
                max_abs = a;
            }
        }

        let min_dim = in_dim.min(out_dim);
        if max_abs == 0.0 {
            return Ok(build_spectrum_report(
                in_dim,
                out_dim,
                vec![0.0f64; min_dim],
                0.0,
                true,
            ));
        }

        // Scale entries by 1/max_abs before forming the Gram matrix to eliminate overflow/underflow.
        let inv_scale = 1.0 / max_abs;
        let mut fro_sq_scaled = 0.0f64;
        for &v in jac_row_major {
            let s = v * inv_scale;
            fro_sq_scaled += s * s;
        }
        let frobenius_norm = fro_sq_scaled.sqrt() * max_abs;
        let frobenius_norm_sq = frobenius_norm * frobenius_norm;
        if !frobenius_norm_sq.is_finite() {
            return Err(InspectError::InvalidArgument(
                "Jacobian Frobenius norm squared overflowed f64",
            ));
        }

        // Build smaller symmetric Gram matrix G of size min_dim × min_dim.
        let mut gram = vec![0.0f64; min_dim * min_dim];
        if in_dim <= out_dim {
            // G = J_tilde^T * J_tilde (in_dim × in_dim)
            for r in 0..out_dim {
                let row = &jac_row_major[r * in_dim..(r + 1) * in_dim];
                for a in 0..in_dim {
                    let va = row[a] * inv_scale;
                    if va == 0.0 {
                        continue;
                    }
                    let g_row = a * in_dim;
                    for b in a..in_dim {
                        gram[g_row + b] += va * (row[b] * inv_scale);
                    }
                }
            }
        } else {
            // G = J_tilde * J_tilde^T (out_dim × out_dim)
            for a in 0..out_dim {
                let row_a = &jac_row_major[a * in_dim..(a + 1) * in_dim];
                for b in a..out_dim {
                    let row_b = &jac_row_major[b * in_dim..(b + 1) * in_dim];
                    let mut sum = 0.0f64;
                    for (&va, &vb) in row_a.iter().zip(row_b.iter()) {
                        sum += (va * inv_scale) * (vb * inv_scale);
                    }
                    gram[a * out_dim + b] = sum;
                }
            }
        }
        // Symmetrize lower triangle
        for a in 0..min_dim {
            for b in (a + 1)..min_dim {
                gram[b * min_dim + a] = gram[a * min_dim + b];
            }
        }

        let eigs = symmetric_jacobi_eigenvalues(&mut gram, min_dim)?;
        let mut singular_values: Vec<f64> = eigs
            .into_iter()
            .map(|lam| lam.max(0.0).sqrt() * max_abs)
            .collect();
        singular_values.sort_by(|a, b| b.total_cmp(a));

        Ok(build_spectrum_report(
            in_dim,
            out_dim,
            singular_values,
            frobenius_norm_sq,
            true,
        ))
    }

    /// Materializes the exact Jacobian via [`Self::exact_jacobian_from_jvp`] and runs
    /// [`Self::analyze_exact_matrix`].
    pub fn analyze_exact_from_jvp<F>(
        in_dim: usize,
        out_dim: usize,
        jvp_fn: F,
    ) -> InspectResult<JacobianSpectrumReport>
    where
        F: FnMut(&[f64]) -> InspectResult<Vec<f64>>,
    {
        let jac = Self::exact_jacobian_from_jvp(in_dim, out_dim, jvp_fn)?;
        Self::analyze_exact_matrix(&jac, out_dim, in_dim)
    }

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

// ============================================================================
// Pure-Rust Numerical Helpers (0-unsafe, 0-unwrap, 0-partial_cmp)
// ============================================================================

fn validate_dims(out_dim: usize, in_dim: usize) -> InspectResult<usize> {
    if in_dim == 0 || out_dim == 0 {
        return Err(InspectError::InvalidArgument(
            "Jacobian in_dim and out_dim must both be > 0",
        ));
    }
    out_dim.checked_mul(in_dim).ok_or(InspectError::InvalidArgument(
        "Jacobian dimensions out_dim * in_dim overflow usize",
    ))
}

fn validate_vector_slice(v: &[f64], expected_len: usize, label: &'static str) -> InspectResult<()> {
    if v.len() != expected_len {
        return Err(InspectError::InvalidArgumentDetail(format!(
            "{label} length {} does not match expected {expected_len}",
            v.len()
        )));
    }
    if v.iter().any(|x| !x.is_finite()) {
        return Err(InspectError::InvalidArgumentDetail(format!(
            "{label} contains non-finite value (NaN or Inf)"
        )));
    }
    Ok(())
}

fn compute_rank_ratio(stable_rank: f64, in_dim: usize, out_dim: usize) -> f64 {
    let min_dim = in_dim.min(out_dim).max(1) as f64;
    stable_rank / min_dim
}

fn build_spectrum_report(
    in_dim: usize,
    out_dim: usize,
    singular_values: Vec<f64>,
    frobenius_norm_sq: f64,
    is_exact: bool,
) -> JacobianSpectrumReport {
    let sigma_max = singular_values.first().copied().unwrap_or(0.0);
    let sigma_min = singular_values.last().copied().unwrap_or(0.0);
    let condition_number = if sigma_max == 0.0 || sigma_min <= sigma_max * 1e-15 {
        f64::INFINITY
    } else {
        sigma_max / sigma_min
    };
    let frobenius_norm = frobenius_norm_sq.max(0.0).sqrt();
    let mean_squared_gain_chi1 = frobenius_norm_sq / (in_dim as f64);
    let stable_rank = if sigma_max > 0.0 {
        frobenius_norm_sq / (sigma_max * sigma_max)
    } else {
        0.0
    };

    let sv_sq_sum: f64 = singular_values.iter().map(|&s| s * s).sum();
    let effective_rank = if sv_sq_sum > 0.0 {
        let mut entropy = 0.0f64;
        for &s in &singular_values {
            let p = (s * s) / sv_sq_sum;
            if p > 0.0 {
                entropy -= p * p.ln();
            }
        }
        entropy.exp()
    } else {
        0.0
    };

    JacobianSpectrumReport {
        in_dim,
        out_dim,
        singular_values,
        sigma_max,
        sigma_min,
        condition_number,
        frobenius_norm_sq,
        frobenius_norm,
        mean_squared_gain_chi1,
        stable_rank,
        effective_rank,
        is_exact,
    }
}

/// Overflow/underflow-safe Euclidean $L_2$ norm of a finite slice.
fn safe_l2_norm(v: &[f64]) -> f64 {
    let mut max_abs = 0.0f64;
    for &x in v {
        let a = x.abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    if max_abs == 0.0 {
        return 0.0;
    }
    let inv = 1.0 / max_abs;
    let mut sum_sq = 0.0f64;
    for &x in v {
        let s = x * inv;
        sum_sq += s * s;
    }
    max_abs * sum_sq.sqrt()
}

#[inline]
fn dot(a: &[f64], b: &[f64]) -> f64 {
    let mut acc = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        acc += x * y;
    }
    acc
}

/// Standard normal draw via Box-Muller transform backed by 53-bit open `(0, 1)` [`PhiloxRng`].
#[inline]
fn next_standard_normal(rng: &mut PhiloxRng) -> f64 {
    let u1 = rng.next_open01_f64();
    let u2 = rng.next_open01_f64();
    (-2.0 * u1.ln()).sqrt() * (core::f64::consts::TAU * u2).cos()
}

/// Two-pass Modified Gram-Schmidt orthonormalization maintaining orthogonality to machine
/// precision. Collapsed vectors are replaced by fresh orthogonal random directions.
fn orthonormalize_mgs2(basis: &mut [Vec<f64>], rng: &mut PhiloxRng) {
    let dim = basis.first().map_or(0, Vec::len);
    if dim == 0 {
        return;
    }

    for i in 0..basis.len() {
        let (prev_basis, rest) = basis.split_at_mut(i);
        let cur = &mut rest[0];

        // Pre-scale to prevent overflow/underflow during inner products.
        let pre_norm = safe_l2_norm(cur);
        if pre_norm > 0.0 {
            let inv = 1.0 / pre_norm;
            for v in cur.iter_mut() {
                *v *= inv;
            }
        }

        for _pass in 0..2 {
            for prev in prev_basis.iter() {
                let proj = dot(prev, cur);
                for (c, &p) in cur.iter_mut().zip(prev.iter()) {
                    *c -= proj * p;
                }
            }
        }

        let norm = safe_l2_norm(cur);
        if norm > 1e-14 {
            let inv = 1.0 / norm;
            for v in cur.iter_mut() {
                *v *= inv;
            }
        } else {
            let mut filled = false;
            for _attempt in 0..4 {
                for v in cur.iter_mut() {
                    *v = next_standard_normal(rng);
                }
                for _pass in 0..2 {
                    for prev in prev_basis.iter() {
                        let proj = dot(prev, cur);
                        for (c, &p) in cur.iter_mut().zip(prev.iter()) {
                            *c -= proj * p;
                        }
                    }
                }
                let n2 = safe_l2_norm(cur);
                if n2 > 1e-14 {
                    let inv = 1.0 / n2;
                    for v in cur.iter_mut() {
                        *v *= inv;
                    }
                    filled = true;
                    break;
                }
            }
            if !filled {
                for v in cur.iter_mut() {
                    *v = 0.0;
                }
            }
        }
    }
}

/// Cyclic Jacobi eigensolver for a dense symmetric `n × n` matrix stored row-major.
///
/// Uses Rutishauser incremental similarity rotations with `hypot` overflow protection and
/// returns the diagonal eigenvalues upon convergence.
fn symmetric_jacobi_eigenvalues(a: &mut [f64], n: usize) -> InspectResult<Vec<f64>> {
    if n == 0 {
        return Ok(Vec::new());
    }
    if a.len() != n * n {
        return Err(InspectError::InvalidArgument(
            "symmetric_jacobi_eigenvalues buffer size mismatch",
        ));
    }
    if n == 1 {
        let v = a[0];
        if !v.is_finite() {
            return Err(InspectError::InvalidArgument(
                "symmetric_jacobi_eigenvalues encountered non-finite entry",
            ));
        }
        return Ok(vec![v]);
    }

    for _sweep in 0..JACOBI_MAX_SWEEPS {
        let mut diag_scale = 0.0f64;
        for i in 0..n {
            let d = a[i * n + i].abs();
            if d > diag_scale {
                diag_scale = d;
            }
        }
        let scale_ref = diag_scale.max(1e-30);

        let mut max_off = 0.0f64;
        for p in 0..n {
            let row_p = p * n;
            for q in (p + 1)..n {
                let off = a[row_p + q].abs();
                if off > max_off {
                    max_off = off;
                }
            }
        }
        if max_off <= 1e-15 * scale_ref {
            break;
        }

        let pair_eps = 1e-16 * scale_ref;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p * n + q];
                if apq.abs() <= pair_eps {
                    continue;
                }
                let app = a[p * n + p];
                let aqq = a[q * n + q];
                let tau = (aqq - app) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + tau.hypot(1.0))
                } else {
                    -1.0 / (-tau + tau.hypot(1.0))
                };
                let c = 1.0 / t.hypot(1.0);
                let s = t * c;
                let rho = s / (1.0 + c);

                a[p * n + p] = app - t * apq;
                a[q * n + q] = aqq + t * apq;
                a[p * n + q] = 0.0;
                a[q * n + p] = 0.0;

                for r in 0..n {
                    if r == p || r == q {
                        continue;
                    }
                    let g = a[r * n + p];
                    let h = a[r * n + q];
                    let new_rp = g - s * (h + rho * g);
                    let new_rq = h + s * (g - rho * h);
                    a[r * n + p] = new_rp;
                    a[p * n + r] = new_rp;
                    a[r * n + q] = new_rq;
                    a[q * n + r] = new_rq;
                }
            }
        }
    }

    let mut eigs = Vec::with_capacity(n);
    for i in 0..n {
        let lam = a[i * n + i];
        if !lam.is_finite() {
            return Err(InspectError::InvalidArgument(
                "symmetric_jacobi_eigenvalues produced non-finite eigenvalue",
            ));
        }
        eigs.push(lam);
    }
    Ok(eigs)
}

// ============================================================================
// Comprehensive Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    /// Generates a deterministic orthogonal `n × n` matrix via Gram-Schmidt on Philox draws.
    fn random_orthogonal_matrix(n: usize, seed: u64) -> Vec<f64> {
        let mut rng = PhiloxRng::from_seed(seed, RngDomain::SKETCH_LINALG);
        let mut cols: Vec<Vec<f64>> = (0..n)
            .map(|_| (0..n).map(|_| next_standard_normal(&mut rng)).collect())
            .collect();
        orthonormalize_mgs2(&mut cols, &mut rng);
        let mut mat = vec![0.0f64; n * n];
        for r in 0..n {
            for c in 0..n {
                mat[r * n + c] = cols[c][r];
            }
        }
        mat
    }

    /// Constructs `J = U * diag(sigmas) * V^T` of shape `m × n` (row-major).
    fn construct_svd_matrix(m: usize, n: usize, sigmas: &[f64], seed: u64) -> Vec<f64> {
        let k = m.min(n);
        assert_eq!(sigmas.len(), k);
        let u = random_orthogonal_matrix(m, seed);
        let v = random_orthogonal_matrix(n, seed ^ 0xA5A5_5A5A);
        let mut jac = vec![0.0f64; m * n];
        for r in 0..m {
            for c in 0..n {
                let mut sum = 0.0f64;
                for s_idx in 0..k {
                    sum += u[r * m + s_idx] * sigmas[s_idx] * v[c * n + s_idx];
                }
                jac[r * n + c] = sum;
            }
        }
        jac
    }

    fn matvec(mat: &[f64], m: usize, n: usize, x: &[f64]) -> Vec<f64> {
        let mut y = vec![0.0f64; m];
        for (r, out) in y.iter_mut().enumerate() {
            let row = &mat[r * n..(r + 1) * n];
            *out = row.iter().zip(x.iter()).map(|(&a, &b)| a * b).sum();
        }
        y
    }

    fn matvec_t(mat: &[f64], m: usize, n: usize, u: &[f64]) -> Vec<f64> {
        let mut g = vec![0.0f64; n];
        for (r, &ur) in u.iter().enumerate().take(m) {
            let row = &mat[r * n..(r + 1) * n];
            for (dst, &val) in g.iter_mut().zip(row.iter()) {
                *dst += val * ur;
            }
        }
        g
    }

    #[test]
    fn exact_svd_diagonal_and_orthogonal_rotated_rectangular_matrices() {
        // Case 1: Tall diagonal matrix (6 x 4)
        let diag_sigmas = [5.0, 3.0, 2.0, 0.5];
        let mut diag_mat = vec![0.0f64; 6 * 4];
        for (i, &s) in diag_sigmas.iter().enumerate() {
            diag_mat[i * 4 + i] = s;
        }
        let rep = JacobianLens::analyze_exact_matrix(&diag_mat, 6, 4).unwrap();
        assert!(rep.is_exact);
        assert_eq!(rep.in_dim, 4);
        assert_eq!(rep.out_dim, 6);
        assert_eq!(rep.singular_values.len(), 4);
        for (got, exp) in rep.singular_values.iter().zip(diag_sigmas.iter()) {
            assert!((got - exp).abs() < 1e-12, "got={got}, exp={exp}");
        }
        let expected_fro_sq: f64 = diag_sigmas.iter().map(|s| s * s).sum();
        let expected_fro = expected_fro_sq.sqrt();
        let expected_cond = 5.0 / 0.5;
        let expected_stable_rank = expected_fro_sq / 25.0;
        let expected_entropy: f64 = diag_sigmas
            .iter()
            .map(|s| {
                let p = (s * s) / expected_fro_sq;
                -p * p.ln()
            })
            .sum();
        let expected_eff_rank = expected_entropy.exp();

        assert!((rep.sigma_max - 5.0).abs() < 1e-12);
        assert!((rep.sigma_min - 0.5).abs() < 1e-12);
        assert!((rep.condition_number - expected_cond).abs() < 1e-10);
        assert!((rep.frobenius_norm_sq - expected_fro_sq).abs() < 1e-10);
        assert!((rep.frobenius_norm - expected_fro).abs() < 1e-10);
        assert!((rep.mean_squared_gain_chi1 - expected_fro_sq / 4.0).abs() < 1e-10);
        assert!((rep.stable_rank - expected_stable_rank).abs() < 1e-10);
        assert!((rep.effective_rank - expected_eff_rank).abs() < 1e-10);

        // Case 2: Wide orthogonal-rotated rectangular matrix (5 x 9) -> exercises J * J^T branch
        let wide_sigmas = [8.5, 4.2, 1.7, 0.9, 0.25];
        let wide_mat = construct_svd_matrix(5, 9, &wide_sigmas, 0x1234_5678);
        let rep_wide = JacobianLens::analyze_exact_matrix(&wide_mat, 5, 9).unwrap();
        assert!(rep_wide.is_exact);
        assert_eq!(rep_wide.singular_values.len(), 5);
        for (got, exp) in rep_wide.singular_values.iter().zip(wide_sigmas.iter()) {
            assert!((got - exp).abs() < 1e-10, "got={got}, exp={exp}");
        }
        let wide_fro_sq: f64 = wide_sigmas.iter().map(|s| s * s).sum();
        let wide_entropy: f64 = wide_sigmas
            .iter()
            .map(|s| {
                let p = (s * s) / wide_fro_sq;
                -p * p.ln()
            })
            .sum();
        assert!((rep_wide.condition_number - (8.5 / 0.25)).abs() < 1e-10);
        assert!((rep_wide.frobenius_norm - wide_fro_sq.sqrt()).abs() < 1e-10);
        assert!((rep_wide.stable_rank - wide_fro_sq / (8.5 * 8.5)).abs() < 1e-10);
        assert!((rep_wide.effective_rank - wide_entropy.exp()).abs() < 1e-10);

        // Case 3: Tall orthogonal-rotated rectangular matrix (10 x 6) -> exercises J^T * J branch
        // via exact_jacobian_from_jvp and exact_jacobian_from_fd
        let tall_sigmas = [6.0, 4.5, 3.0, 2.0, 1.2, 0.4];
        let tall_mat = construct_svd_matrix(10, 6, &tall_sigmas, 0x9988_7766);
        let rep_jvp = JacobianLens::analyze_exact_from_jvp(6, 10, |v| {
            Ok(matvec(&tall_mat, 10, 6, v))
        })
        .unwrap();
        for (got, exp) in rep_jvp.singular_values.iter().zip(tall_sigmas.iter()) {
            assert!((got - exp).abs() < 1e-10, "got={got}, exp={exp}");
        }

        let x0 = [0.3, -1.2, 0.5, 2.1, -0.7, 0.9];
        let fd_jac =
            JacobianLens::exact_jacobian_from_fd(&x0, 1e-6, |x| Ok(matvec(&tall_mat, 10, 6, x)))
                .unwrap();
        let rep_fd = JacobianLens::analyze_exact_matrix(&fd_jac, 10, 6).unwrap();
        for (got, exp) in rep_fd.singular_values.iter().zip(tall_sigmas.iter()) {
            assert!((got - exp).abs() < 1e-8, "fd got={got}, exp={exp}");
        }
    }

    #[test]
    fn matrix_free_subspace_iteration_and_hutchinson_match_exact_48x32() {
        let (out_dim, in_dim) = (48usize, 32usize);
        let mut sigmas = Vec::with_capacity(in_dim);
        for i in 0..in_dim {
            // Smooth geometric decay with distinct top singular values
            sigmas.push(12.0 * 0.82f64.powi(i as i32));
        }
        let jac = construct_svd_matrix(out_dim, in_dim, &sigmas, 0xCAFE_BABE);

        let exact = JacobianLens::analyze_exact_matrix(&jac, out_dim, in_dim).unwrap();
        let cfg = JacobianLensConfig {
            power_iters: 32,
            top_k: 8,
            hutchinson_probes: 64,
            seed: 0x51A0_7AC0,
            ..JacobianLensConfig::default()
        };
        let lens = JacobianLens::new(cfg).unwrap();
        let mf = lens
            .analyze_matrix_free(
                in_dim,
                out_dim,
                |v| Ok(matvec(&jac, out_dim, in_dim, v)),
                |u| Ok(matvec_t(&jac, out_dim, in_dim, u)),
            )
            .unwrap();

        assert!(!mf.is_exact);
        assert_eq!(mf.singular_values.len(), 8);
        assert!(
            (mf.sigma_max - exact.sigma_max).abs() < 1e-4,
            "mf.sigma_max={} exact.sigma_max={}",
            mf.sigma_max,
            exact.sigma_max
        );
        for (idx, (&got, &exp)) in mf
            .singular_values
            .iter()
            .zip(exact.singular_values.iter())
            .enumerate()
        {
            assert!(
                (got - exp).abs() < 1e-3,
                "sv[{idx}] mismatch: got={got}, exp={exp}"
            );
        }

        // Hutchinson Frobenius norm relative error bound for 64 Rademacher probes
        let rel_fro_err = (mf.frobenius_norm - exact.frobenius_norm).abs() / exact.frobenius_norm;
        assert!(
            rel_fro_err < 0.25,
            "Hutchinson Frobenius norm error too high: mf={} exact={} rel_err={rel_fro_err}",
            mf.frobenius_norm,
            exact.frobenius_norm
        );
    }

    #[test]
    fn dynamical_isometry_profile_4_layer_stack_and_findings() {
        let dim = 8usize;
        let q0 = random_orthogonal_matrix(dim, 0x1001);
        let q1: Vec<f64> = random_orthogonal_matrix(dim, 0x1002)
            .into_iter()
            .map(|v| v * 0.02)
            .collect();
        let q2 = random_orthogonal_matrix(dim, 0x1003);
        let q3: Vec<f64> = random_orthogonal_matrix(dim, 0x1004)
            .into_iter()
            .map(|v| v * 250.0)
            .collect();

        let jvp0 = |v: &[f64]| Ok(matvec(&q0, dim, dim, v));
        let vjp0 = |u: &[f64]| Ok(matvec_t(&q0, dim, dim, u));
        let jvp1 = |v: &[f64]| Ok(matvec(&q1, dim, dim, v));
        let vjp1 = |u: &[f64]| Ok(matvec_t(&q1, dim, dim, u));
        let jvp2 = |v: &[f64]| Ok(matvec(&q2, dim, dim, v));
        let vjp2 = |u: &[f64]| Ok(matvec_t(&q2, dim, dim, u));
        let jvp3 = |v: &[f64]| Ok(matvec(&q3, dim, dim, v));
        let vjp3 = |u: &[f64]| Ok(matvec_t(&q3, dim, dim, u));

        let layers: Vec<LayerJacobianSpec<'_>> = vec![
            ("block0_norm", dim, dim, &jvp0, &vjp0),
            ("block1_vanish", dim, dim, &jvp1, &vjp1),
            ("block2_norm", dim, dim, &jvp2, &vjp2),
            ("block3_explode", dim, dim, &jvp3, &vjp3),
        ];

        let lens = JacobianLens::default();
        let profile = lens.analyze_dynamical_isometry(&layers).unwrap();

        assert_eq!(profile.layers.len(), 4);
        assert_eq!(profile.worst_vanishing_layer, Some(1));
        assert_eq!(profile.worst_exploding_layer, Some(3));
        assert_eq!(profile.worst_rank_collapse_layer, None);

        let expected_total_log_gain = 1.0f64.ln() + 0.02f64.ln() + 1.0f64.ln() + 250.0f64.ln();
        assert!(
            (profile.total_log_gain - expected_total_log_gain).abs() < 1e-10,
            "total_log_gain={} expected={expected_total_log_gain}",
            profile.total_log_gain
        );
        assert!((profile.layers[1].sigma_max - 0.02).abs() < 1e-10);
        assert!((profile.layers[1].mean_squared_gain_chi1 - 4e-4).abs() < 1e-12);
        assert!((profile.layers[3].sigma_max - 250.0).abs() < 1e-10);

        // Emit findings via append_findings for each layer and verify exact categories/severities.
        let mut inspect_report = InspectReport::new(42);
        let mats = [
            (0u32, "block0_norm", &q0),
            (1u32, "block1_vanish", &q1),
            (2u32, "block2_norm", &q2),
            (3u32, "block3_explode", &q3),
        ];
        for (pid, name, mat) in mats {
            let spec = JacobianLens::analyze_exact_matrix(mat, dim, dim).unwrap();
            lens.append_findings(pid, name, &spec, &mut inspect_report);
        }

        assert!(inspect_report.has_critical());
        assert!(inspect_report
            .findings
            .iter()
            .any(|f| f.path_id == 0 && f.category == "jacobian_healthy" && f.severity == SeverityLevel::Info));
        assert!(inspect_report
            .findings
            .iter()
            .any(|f| f.path_id == 1 && f.category == "jacobian_vanishing"));
        assert!(inspect_report
            .findings
            .iter()
            .any(|f| f.path_id == 2 && f.category == "jacobian_healthy" && f.severity == SeverityLevel::Info));
        assert!(inspect_report
            .findings
            .iter()
            .any(|f| f.path_id == 3 && f.category == "jacobian_exploding" && f.severity == SeverityLevel::Critical));
    }

    #[test]
    fn sensitivity_map_ranks_dominant_input_columns() {
        // 3 x 5 matrix where column norms are known exactly:
        // col 0: sqrt(1^2 + 0 + 0) = 1.0
        // col 1: sqrt(3^2 + 4^2 + 0) = 5.0
        // col 2: sqrt(0 + 0 + 0.5^2) = 0.5
        // col 3: sqrt(6^2 + 8^2 + 0) = 10.0
        // col 4: sqrt(2^2 + 2^2 + 1^2) = 3.0
        let jac = vec![
            1.0, 3.0, 0.0, 6.0, 2.0, // row 0: sqrt(1+9+0+36+4) = sqrt(50)
            0.0, 4.0, 0.0, 8.0, 2.0, // row 1: sqrt(0+16+0+64+4) = sqrt(84)
            0.0, 0.0, 0.5, 0.0, 1.0, // row 2: sqrt(0.25 + 1.0) = sqrt(1.25)
        ];

        let smap = JacobianLens::sensitivity_from_matrix(&jac, 3, 5, 3).unwrap();
        assert_eq!(smap.in_dim, 5);
        assert_eq!(smap.out_dim, 3);
        let expected_cols = [1.0, 5.0, 0.5, 10.0, 3.0];
        for (got, exp) in smap.input_l2_sensitivities.iter().zip(expected_cols.iter()) {
            assert!((got - exp).abs() < 1e-12);
        }
        let expected_rows = [50.0f64.sqrt(), 84.0f64.sqrt(), 1.25f64.sqrt()];
        for (got, exp) in smap
            .output_l2_sensitivities
            .iter()
            .zip(expected_rows.iter())
        {
            assert!((got - exp).abs() < 1e-12);
        }
        assert_eq!(smap.top_influential_inputs.len(), 3);
        assert_eq!(smap.top_influential_inputs[0].0, 3);
        assert!((smap.top_influential_inputs[0].1 - 10.0).abs() < 1e-12);
        assert_eq!(smap.top_influential_inputs[1].0, 1);
        assert!((smap.top_influential_inputs[1].1 - 5.0).abs() < 1e-12);
        assert_eq!(smap.top_influential_inputs[2].0, 4);
        assert!((smap.top_influential_inputs[2].1 - 3.0).abs() < 1e-12);
    }

    #[test]
    fn non_finite_jacobian_and_callbacks_rejected_cleanly_without_panic() {
        let nan_jac = [1.0, f64::NAN, 0.0, 1.0];
        assert!(JacobianLens::analyze_exact_matrix(&nan_jac, 2, 2).is_err());
        assert!(JacobianLens::sensitivity_from_matrix(&nan_jac, 2, 2, 2).is_err());

        let inf_jac = [1.0, 0.0, f64::INFINITY, 1.0];
        assert!(JacobianLens::analyze_exact_matrix(&inf_jac, 2, 2).is_err());

        let jvp_nan = JacobianLens::exact_jacobian_from_jvp(2, 2, |_| Ok(vec![1.0, f64::NAN]));
        assert!(jvp_nan.is_err());

        let fd_nan = JacobianLens::exact_jacobian_from_fd(&[1.0, f64::NAN], 1e-5, |x| Ok(x.to_vec()));
        assert!(fd_nan.is_err());

        let lens = JacobianLens::default();
        let mf_inf = lens.analyze_matrix_free(
            4,
            4,
            |_| Ok(vec![f64::NEG_INFINITY; 4]),
            |u| Ok(u.to_vec()),
        );
        assert!(mf_inf.is_err());

        // Also verify append_findings reports Critical on a non-finite report without panicking.
        let bad_report = JacobianSpectrumReport {
            in_dim: 4,
            out_dim: 4,
            singular_values: vec![f64::NAN],
            sigma_max: f64::NAN,
            sigma_min: f64::NAN,
            condition_number: f64::NAN,
            frobenius_norm_sq: f64::NAN,
            frobenius_norm: f64::NAN,
            mean_squared_gain_chi1: f64::NAN,
            stable_rank: f64::NAN,
            effective_rank: f64::NAN,
            is_exact: true,
        };
        let mut out = InspectReport::new(7);
        lens.append_findings(99, "corrupt_layer", &bad_report, &mut out);
        assert!(out.has_critical());
        assert_eq!(out.findings.len(), 1);
        assert_eq!(out.findings[0].category, "jacobian_non_finite");
    }

    #[test]
    fn rank_collapse_and_ill_conditioned_diagnostics() {
        // Rank-1 matrix of size 16 x 16 -> stable_rank = 1.0, ratio = 1/16 = 0.0625 < 0.15
        let mut rank1 = vec![0.0f64; 16 * 16];
        for r in 0..16 {
            for c in 0..16 {
                rank1[r * 16 + c] = 0.25; // ||J||_F = 4.0, sigma_max = 4.0, sigma_min = 0.0
            }
        }
        let rep = JacobianLens::analyze_exact_matrix(&rank1, 16, 16).unwrap();
        assert!((rep.sigma_max - 4.0).abs() < 1e-10);
        assert!((rep.stable_rank - 1.0).abs() < 1e-10);
        assert!((rep.effective_rank - 1.0).abs() < 1e-10);
        assert!(!rep.condition_number.is_finite());

        let lens = JacobianLens::default();
        let mut out = InspectReport::new(10);
        lens.append_findings(5, "collapsed_proj", &rep, &mut out);
        assert!(out
            .findings
            .iter()
            .any(|f| f.category == "jacobian_rank_collapse" && f.severity == SeverityLevel::Warn));
        assert!(out
            .findings
            .iter()
            .any(|f| f.category == "jacobian_ill_conditioned"));
    }

    #[test]
    fn zero_matrix_determinism_and_auto_matrix_free_isometry_switch() {
        // Zero Jacobian must produce clean finite zeros (no NaN) and infinite condition number.
        let zero = vec![0.0f64; 16];
        let exact_zero = JacobianLens::analyze_exact_matrix(&zero, 4, 4).unwrap();
        assert_eq!(exact_zero.sigma_max, 0.0);
        assert_eq!(exact_zero.frobenius_norm, 0.0);
        assert_eq!(exact_zero.stable_rank, 0.0);
        assert_eq!(exact_zero.effective_rank, 0.0);
        assert!(!exact_zero.condition_number.is_finite());

        let lens = JacobianLens::default();
        let mf_zero = lens
            .analyze_matrix_free(4, 4, |_| Ok(vec![0.0; 4]), |_| Ok(vec![0.0; 4]))
            .unwrap();
        assert_eq!(mf_zero.sigma_max, 0.0);
        assert_eq!(mf_zero.frobenius_norm, 0.0);
        assert_eq!(mf_zero.stable_rank, 0.0);
        assert_eq!(mf_zero.effective_rank, 0.0);

        // Determinism + auto switch in analyze_dynamical_isometry (wide exact-VJP + large >32 matrix-free)
        let wide_sigmas: Vec<f64> = (0..12).map(|i| 2.0 - 0.05 * (i as f64)).collect();
        let wide_mat = construct_svd_matrix(12, 40, &wide_sigmas, 0x5555_1111);
        let large_sigmas: Vec<f64> = (0..40).map(|i| 3.5 * 0.9f64.powi(i as i32)).collect();
        let large_mat = construct_svd_matrix(40, 40, &large_sigmas, 0x6666_2222);

        let jvp_wide = |v: &[f64]| Ok(matvec(&wide_mat, 12, 40, v));
        let vjp_wide = |u: &[f64]| Ok(matvec_t(&wide_mat, 12, 40, u));
        let jvp_large = |v: &[f64]| Ok(matvec(&large_mat, 40, 40, v));
        let vjp_large = |u: &[f64]| Ok(matvec_t(&large_mat, 40, 40, u));

        let layers: Vec<LayerJacobianSpec<'_>> = vec![
            ("wide_vjp_exact", 40, 12, &jvp_wide, &vjp_wide),
            ("large_matrix_free", 40, 40, &jvp_large, &vjp_large),
        ];
        let p1 = lens.analyze_dynamical_isometry(&layers).unwrap();
        let p2 = lens.analyze_dynamical_isometry(&layers).unwrap();
        assert!((p1.layers[0].sigma_max - 2.0).abs() < 1e-10);
        assert!((p1.layers[1].sigma_max - 3.5).abs() < 1e-4);
        assert_eq!(p1.total_log_gain.to_bits(), p2.total_log_gain.to_bits());

        let mut report = InspectReport::new(100);
        lens.append_profile_findings(10, &p1, &mut report);
        assert_eq!(report.findings.len(), 2);
    }

    #[test]
    fn invalid_config_and_dimensions_rejected() {
        let mut bad = JacobianLensConfig::default();
        bad.power_iters = 0;
        assert!(JacobianLens::new(bad).is_err());

        bad = JacobianLensConfig::default();
        bad.rank_collapse_ratio = 0.0;
        assert!(JacobianLens::new(bad).is_err());

        assert!(JacobianLens::analyze_exact_matrix(&[], 0, 4).is_err());
        assert!(JacobianLens::analyze_exact_matrix(&[1.0, 2.0], 2, 2).is_err());
    }
}
