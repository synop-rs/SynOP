//! Information theory & optimal transport distances:
//! - `shannon_entropy`: $H(P) = -\sum_i p_i \ln p_i$
//! - `cross_entropy`: $H(P, Q) = -\sum_i p_i \ln q_i$
//! - `kl_divergence`: $D_{\mathrm{KL}}(P \| Q) = \sum_i p_i \ln(p_i / q_i)$
//! - `js_divergence`: symmetric Jensen-Shannon divergence $D_{\mathrm{JS}}(P \| Q) \in [0, \ln 2]$
//! - `wasserstein_1d`: exact 1-Wasserstein (Earth Mover's) distance between empirical 1D samples
//! - `mutual_information_2d`: $I(X; Y) = \sum_{i,j} p_{ij} \ln \frac{p_{ij}}{p_i p_j}$

use synop_compute::{ComputeError, ComputeResult};

use super::{check_finite_f64, check_finite_slice_f64};

fn validate_prob_dist(p: &[f64], op: &'static str) -> ComputeResult<()> {
    if p.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "probability: distribution must be non-empty",
        ));
    }
    check_finite_slice_f64(p, op)?;
    if p.iter().any(|&v| v < -1e-12) {
        return Err(ComputeError::InvalidArgument(
            "probability: probabilities must be non-negative",
        ));
    }
    let sum: f64 = p.iter().sum();
    if (sum - 1.0).abs() > 1e-5 {
        return Err(ComputeError::InvalidArgument(
            "probability: distribution must sum to 1",
        ));
    }
    Ok(())
}

/// Shannon entropy $H(P) = -\sum_i p_i \ln p_i$ (in nats), using $0 \ln 0 = 0$.
pub fn shannon_entropy(p: &[f64]) -> ComputeResult<f64> {
    validate_prob_dist(p, "probability::shannon_entropy")?;
    let mut h = 0.0f64;
    for &pi in p {
        if pi > 0.0 {
            h -= pi * pi.ln();
        }
    }
    check_finite_f64(h.max(0.0), "probability::shannon_entropy", 0)
}

/// Cross entropy $H(P, Q) = -\sum_i p_i \ln q_i$ (in nats).
pub fn cross_entropy(p: &[f64], q: &[f64]) -> ComputeResult<f64> {
    if p.len() != q.len() {
        return Err(ComputeError::InvalidArgument(
            "cross_entropy: distribution length mismatch",
        ));
    }
    validate_prob_dist(p, "probability::cross_entropy")?;
    validate_prob_dist(q, "probability::cross_entropy")?;
    let mut h = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 0.0 {
            if qi <= 0.0 {
                return Err(ComputeError::InvalidArgument(
                    "cross_entropy: q_i == 0 where p_i > 0 (infinite divergence)",
                ));
            }
            h -= pi * qi.ln();
        }
    }
    check_finite_f64(h, "probability::cross_entropy", 0)
}

/// Kullback-Leibler divergence $D_{\mathrm{KL}}(P \| Q) = \sum_i p_i \ln(p_i / q_i) \ge 0$ (in nats).
pub fn kl_divergence(p: &[f64], q: &[f64]) -> ComputeResult<f64> {
    if p.len() != q.len() {
        return Err(ComputeError::InvalidArgument(
            "kl_divergence: distribution length mismatch",
        ));
    }
    validate_prob_dist(p, "probability::kl_divergence")?;
    validate_prob_dist(q, "probability::kl_divergence")?;
    let mut kl = 0.0f64;
    for (&pi, &qi) in p.iter().zip(q.iter()) {
        if pi > 0.0 {
            if qi <= 0.0 {
                return Err(ComputeError::InvalidArgument(
                    "kl_divergence: q_i == 0 where p_i > 0 (infinite KL divergence)",
                ));
            }
            kl += pi * (pi / qi).ln();
        }
    }
    check_finite_f64(kl.max(0.0), "probability::kl_divergence", 0)
}

/// Symmetric Jensen-Shannon divergence $D_{\mathrm{JS}}(P \| Q) = \frac{1}{2} D_{\mathrm{KL}}(P \| M) + \frac{1}{2} D_{\mathrm{KL}}(Q \| M)$
/// where $M = \frac{1}{2}(P + Q)$. Bounded in $[0, \ln 2]$.
pub fn js_divergence(p: &[f64], q: &[f64]) -> ComputeResult<f64> {
    if p.len() != q.len() {
        return Err(ComputeError::InvalidArgument(
            "js_divergence: distribution length mismatch",
        ));
    }
    validate_prob_dist(p, "probability::js_divergence")?;
    validate_prob_dist(q, "probability::js_divergence")?;
    let m: Vec<f64> = p.iter().zip(q.iter()).map(|(&a, &b)| 0.5 * (a + b)).collect();
    let d1 = kl_divergence(p, &m)?;
    let d2 = kl_divergence(q, &m)?;
    check_finite_f64(0.5 * (d1 + d2), "probability::js_divergence", 0)
}

/// Exact 1-Wasserstein (Earth Mover's) distance between two empirical 1D sample sets `u` and `v`:
/// $$W_1(\mu, \nu) = \int_{-\infty}^{\infty} |F_\mu(t) - F_\nu(t)|\,dt.$$
/// Handles unequal sample sizes exactly in $O((n+m)\log(n+m))$.
pub fn wasserstein_1d(u_samples: &[f64], v_samples: &[f64]) -> ComputeResult<f64> {
    if u_samples.is_empty() || v_samples.is_empty() {
        return Err(ComputeError::InvalidArgument(
            "wasserstein_1d: both sample slices must be non-empty",
        ));
    }
    check_finite_slice_f64(u_samples, "probability::wasserstein_1d")?;
    check_finite_slice_f64(v_samples, "probability::wasserstein_1d")?;

    let mut u = u_samples.to_vec();
    let mut v = v_samples.to_vec();
    u.sort_by(|a, b| a.total_cmp(b));
    v.sort_by(|a, b| a.total_cmp(b));

    let inv_nu = 1.0 / (u.len() as f64);
    let inv_nv = 1.0 / (v.len() as f64);

    let mut all = Vec::with_capacity(u.len() + v.len());
    all.extend_from_slice(&u);
    all.extend_from_slice(&v);
    all.sort_by(|a, b| a.total_cmp(b));

    let mut i = 0usize;
    let mut j = 0usize;
    let mut dist = 0.0f64;
    for w in all.windows(2) {
        let x0 = w[0];
        let x1 = w[1];
        while i < u.len() && u[i] <= x0 {
            i += 1;
        }
        while j < v.len() && v[j] <= x0 {
            j += 1;
        }
        let cdf_u = (i as f64) * inv_nu;
        let cdf_v = (j as f64) * inv_nv;
        dist += (cdf_u - cdf_v).abs() * (x1 - x0);
    }
    check_finite_f64(dist, "probability::wasserstein_1d", 0)
}

/// Mutual information $I(X; Y) = \sum_{i,j} p_{ij} \ln \frac{p_{ij}}{p_i p_j}$ (in nats)
/// for a row-major `rows x cols` joint probability table.
pub fn mutual_information_2d(joint: &[f64], rows: usize, cols: usize) -> ComputeResult<f64> {
    if rows == 0 || cols == 0 || joint.len() != rows * cols {
        return Err(ComputeError::InvalidArgument(
            "mutual_information_2d: joint table length must equal rows * cols with rows,cols >= 1",
        ));
    }
    validate_prob_dist(joint, "probability::mutual_information_2d")?;
    let mut px = vec![0.0f64; rows];
    let mut py = vec![0.0f64; cols];
    for r in 0..rows {
        for c in 0..cols {
            let p = joint[r * cols + c];
            px[r] += p;
            py[c] += p;
        }
    }
    let mut mi = 0.0f64;
    for r in 0..rows {
        for c in 0..cols {
            let p = joint[r * cols + c];
            if p > 0.0 {
                mi += p * (p / (px[r] * py[c])).ln();
            }
        }
    }
    check_finite_f64(mi.max(0.0), "probability::mutual_information_2d", 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn entropy_kl_js_wasserstein_and_mutual_information() {
        let p = [0.5, 0.5];
        let q = [0.25, 0.75];
        assert!((shannon_entropy(&p).unwrap() - 2.0_f64.ln()).abs() < 1e-13);

        // H(P, Q) == H(P) + KL(P || Q)
        let ce = cross_entropy(&p, &q).unwrap();
        let h = shannon_entropy(&p).unwrap();
        let kl = kl_divergence(&p, &q).unwrap();
        assert!((ce - (h + kl)).abs() < 1e-13);

        // JS is symmetric and <= ln(2)
        let js1 = js_divergence(&p, &q).unwrap();
        let js2 = js_divergence(&q, &p).unwrap();
        assert!((js1 - js2).abs() < 1e-14);
        assert!(js1 > 0.0 && js1 <= 2.0_f64.ln());

        // Disjoint support => JS == ln(2)
        let js_max = js_divergence(&[1.0, 0.0], &[0.0, 1.0]).unwrap();
        assert!((js_max - 2.0_f64.ln()).abs() < 1e-13);

        // W1([0, 1], [2, 3]) == 2.0; W1([0], [1, 3]) == 2.0
        assert!((wasserstein_1d(&[0.0, 1.0], &[2.0, 3.0]).unwrap() - 2.0).abs() < 1e-13);
        assert!((wasserstein_1d(&[0.0], &[1.0, 3.0]).unwrap() - 2.0).abs() < 1e-13);

        // Independent joint => MI == 0; perfectly correlated binary => MI == ln(2)
        let indep = [0.25, 0.25, 0.25, 0.25];
        assert!(mutual_information_2d(&indep, 2, 2).unwrap().abs() < 1e-13);
        let corr = [0.5, 0.0, 0.0, 0.5];
        assert!((mutual_information_2d(&corr, 2, 2).unwrap() - 2.0_f64.ln()).abs() < 1e-13);
    }
}
