//! Numerical root-finding, fixed-point iteration, and adaptive quadrature solvers:
//! - `AnalysisEngine::fixed_point`: Banach contraction iteration
//! - `AnalysisEngine::newton_1d`: 1D Newton-Raphson root finder
//! - `bisection_1d`: bracketed root finder guaranteed to converge on sign-changing intervals
//! - `secant_1d`: derivative-free superlinear 1D root finder
//! - `adaptive_simpson_1d`: recursive error-controlled Simpson quadrature $\int_a^b f(x)\,dx$

use synop_compute::{ComputeError, ComputeResult};

use crate::engine::AnalysisEngine;

use super::norms::{NormKind, vector_distance};
use super::{check_finite_f64, check_finite_slice_f64};

/// Bracketed 1D bisection root finder on `[a, b]` requiring $f(a) \cdot f(b) \le 0$.
pub fn bisection_1d<F>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_iters: usize,
) -> ComputeResult<(f64, usize)>
where
    F: FnMut(f64) -> ComputeResult<f64>,
{
    let mut lo = check_finite_f64(a, "analysis::bisection_1d", 0)?;
    let mut hi = check_finite_f64(b, "analysis::bisection_1d", 1)?;
    check_finite_f64(tol, "analysis::bisection_1d", 2)?;
    if lo > hi || tol <= 0.0 || max_iters == 0 {
        return Err(ComputeError::InvalidArgument(
            "bisection_1d: require a <= b, tol > 0, max_iters >= 1",
        ));
    }
    let mut flo = check_finite_f64(f(lo)?, "analysis::bisection_1d", 0)?;
    let fhi = check_finite_f64(f(hi)?, "analysis::bisection_1d", 1)?;
    if flo.abs() <= tol {
        return Ok((lo, 0));
    }
    if fhi.abs() <= tol {
        return Ok((hi, 0));
    }
    if flo * fhi > 0.0 {
        return Err(ComputeError::InvalidArgument(
            "bisection_1d: f(a) and f(b) must have opposite signs",
        ));
    }
    for iter in 1..=max_iters {
        let mid = 0.5 * (lo + hi);
        let fmid = check_finite_f64(f(mid)?, "analysis::bisection_1d", iter)?;
        if fmid.abs() <= tol || 0.5 * (hi - lo) <= tol {
            return Ok((mid, iter));
        }
        if flo * fmid <= 0.0 {
            hi = mid;
        } else {
            lo = mid;
            flo = fmid;
        }
    }
    Ok((0.5 * (lo + hi), max_iters))
}

/// Derivative-free 1D secant root finder starting from `(x0, x1)`.
pub fn secant_1d<F>(
    mut f: F,
    x0: f64,
    x1: f64,
    tol: f64,
    max_iters: usize,
) -> ComputeResult<(f64, usize)>
where
    F: FnMut(f64) -> ComputeResult<f64>,
{
    let mut a = check_finite_f64(x0, "analysis::secant_1d", 0)?;
    let mut b = check_finite_f64(x1, "analysis::secant_1d", 1)?;
    check_finite_f64(tol, "analysis::secant_1d", 2)?;
    if tol <= 0.0 || max_iters == 0 {
        return Err(ComputeError::InvalidArgument(
            "secant_1d: tol > 0 and max_iters >= 1 required",
        ));
    }
    let mut fa = check_finite_f64(f(a)?, "analysis::secant_1d", 0)?;
    let mut fb = check_finite_f64(f(b)?, "analysis::secant_1d", 1)?;
    for iter in 1..=max_iters {
        if fb.abs() <= tol {
            return Ok((b, iter));
        }
        let denom = fb - fa;
        if denom.abs() < 1e-15 {
            return Err(ComputeError::InvalidArgument(
                "secant_1d: stagnant secant denominator",
            ));
        }
        let next = check_finite_f64(b - fb * (b - a) / denom, "analysis::secant_1d", iter)?;
        if (next - b).abs() <= tol {
            return Ok((next, iter));
        }
        a = b;
        fa = fb;
        b = next;
        fb = check_finite_f64(f(b)?, "analysis::secant_1d", iter)?;
    }
    Ok((b, max_iters))
}

#[allow(clippy::too_many_arguments)]
fn adaptive_simpson_rec<F>(
    f: &mut F,
    a: f64,
    b: f64,
    fa: f64,
    fm: f64,
    fb: f64,
    whole: f64,
    tol: f64,
    depth: usize,
) -> ComputeResult<f64>
where
    F: FnMut(f64) -> ComputeResult<f64>,
{
    let m = 0.5 * (a + b);
    let lm = 0.5 * (a + m);
    let rm = 0.5 * (m + b);
    let flm = check_finite_f64(f(lm)?, "analysis::adaptive_simpson_1d", depth)?;
    let frm = check_finite_f64(f(rm)?, "analysis::adaptive_simpson_1d", depth)?;

    let left = (m - a) / 6.0 * (fa + 4.0 * flm + fm);
    let right = (b - m) / 6.0 * (fm + 4.0 * frm + fb);
    let delta = left + right - whole;
    if depth == 0 || delta.abs() <= 15.0 * tol {
        return Ok(left + right + delta / 15.0);
    }
    let l_val = adaptive_simpson_rec(f, a, m, fa, flm, fm, left, 0.5 * tol, depth - 1)?;
    let r_val = adaptive_simpson_rec(f, m, b, fm, frm, fb, right, 0.5 * tol, depth - 1)?;
    Ok(l_val + r_val)
}

/// Adaptive Simpson definite quadrature computing $\int_a^b f(x)\,dx$ to accuracy `tol`
/// (with Richardson 1/15 error extrapolation and bounded recursion depth `max_depth`).
pub fn adaptive_simpson_1d<F>(
    mut f: F,
    a: f64,
    b: f64,
    tol: f64,
    max_depth: usize,
) -> ComputeResult<f64>
where
    F: FnMut(f64) -> ComputeResult<f64>,
{
    check_finite_f64(a, "analysis::adaptive_simpson_1d", 0)?;
    check_finite_f64(b, "analysis::adaptive_simpson_1d", 1)?;
    check_finite_f64(tol, "analysis::adaptive_simpson_1d", 2)?;
    if tol <= 0.0 || max_depth == 0 {
        return Err(ComputeError::InvalidArgument(
            "adaptive_simpson_1d: tol > 0 and max_depth >= 1 required",
        ));
    }
    if (b - a).abs() == 0.0 {
        return Ok(0.0);
    }
    let m = 0.5 * (a + b);
    let fa = check_finite_f64(f(a)?, "analysis::adaptive_simpson_1d", 0)?;
    let fm = check_finite_f64(f(m)?, "analysis::adaptive_simpson_1d", 1)?;
    let fb = check_finite_f64(f(b)?, "analysis::adaptive_simpson_1d", 2)?;
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);
    let res = adaptive_simpson_rec(&mut f, a, b, fa, fm, fb, whole, tol, max_depth)?;
    check_finite_f64(res, "analysis::adaptive_simpson_1d", 0)
}

impl AnalysisEngine {
    /// Banach fixed-point solver iterating $x_{k+1} = g(x_k)$ until $\|x_{k+1} - x_k\|_2 \le \text{tol}$.
    pub fn fixed_point<F>(
        &self,
        mut g: F,
        x0: &[f64],
        tol: f64,
        max_iters: usize,
    ) -> ComputeResult<(Vec<f64>, usize)>
    where
        F: FnMut(&[f64]) -> ComputeResult<Vec<f64>>,
    {
        check_finite_slice_f64(x0, "AnalysisEngine::fixed_point")?;
        check_finite_f64(tol, "AnalysisEngine::fixed_point", 0)?;
        if x0.is_empty() || tol <= 0.0 || max_iters == 0 {
            return Err(ComputeError::InvalidArgument(
                "fixed_point: invalid x0, tol, or max_iters",
            ));
        }
        let mut cur = x0.to_vec();
        for iter in 1..=max_iters {
            let next = g(&cur)?;
            if next.len() != cur.len() {
                return Err(ComputeError::InvalidArgument(
                    "fixed_point: g(x) changed dimension",
                ));
            }
            check_finite_slice_f64(&next, "AnalysisEngine::fixed_point")?;
            let dist = vector_distance(&cur, &next, NormKind::L2)?;
            cur = next;
            if dist <= tol {
                return Ok((cur, iter));
            }
        }
        Ok((cur, max_iters))
    }

    /// 1D Newton-Raphson root finder solving $f(x) = 0$.
    pub fn newton_1d<F, DF>(
        &self,
        mut f: F,
        mut df: DF,
        x0: f64,
        tol: f64,
        max_iters: usize,
    ) -> ComputeResult<(f64, usize)>
    where
        F: FnMut(f64) -> ComputeResult<f64>,
        DF: FnMut(f64) -> ComputeResult<f64>,
    {
        let mut x = check_finite_f64(x0, "AnalysisEngine::newton_1d", 0)?;
        check_finite_f64(tol, "AnalysisEngine::newton_1d", 1)?;
        if tol <= 0.0 || max_iters == 0 {
            return Err(ComputeError::InvalidArgument(
                "newton_1d: tol > 0 and max_iters >= 1 required",
            ));
        }
        for iter in 1..=max_iters {
            let fx = check_finite_f64(f(x)?, "AnalysisEngine::newton_1d", iter)?;
            if fx.abs() <= tol {
                return Ok((x, iter));
            }
            let dfx = check_finite_f64(df(x)?, "AnalysisEngine::newton_1d", iter)?;
            if dfx.abs() < 1e-15 {
                return Err(ComputeError::InvalidArgument(
                    "newton_1d: near-zero derivative",
                ));
            }
            let next = check_finite_f64(x - fx / dfx, "AnalysisEngine::newton_1d", iter)?;
            if (next - x).abs() <= tol {
                return Ok((next, iter));
            }
            x = next;
        }
        Ok((x, max_iters))
    }

    pub fn bisection_1d<F>(
        &self,
        f: F,
        a: f64,
        b: f64,
        tol: f64,
        max_iters: usize,
    ) -> ComputeResult<(f64, usize)>
    where
        F: FnMut(f64) -> ComputeResult<f64>,
    {
        bisection_1d(f, a, b, tol, max_iters)
    }

    pub fn secant_1d<F>(
        &self,
        f: F,
        x0: f64,
        x1: f64,
        tol: f64,
        max_iters: usize,
    ) -> ComputeResult<(f64, usize)>
    where
        F: FnMut(f64) -> ComputeResult<f64>,
    {
        secant_1d(f, x0, x1, tol, max_iters)
    }

    pub fn adaptive_simpson_1d<F>(
        &self,
        f: F,
        a: f64,
        b: f64,
        tol: f64,
        max_depth: usize,
    ) -> ComputeResult<f64>
    where
        F: FnMut(f64) -> ComputeResult<f64>,
    {
        adaptive_simpson_1d(f, a, b, tol, max_depth)
    }
}

#[cfg(test)]
mod tests {
    use synop_compute::ComputeContext;

    use super::*;
    use crate::analysis::domain::Domain;

    #[test]
    fn analysis_engine_mc_integral_laplacian_divergence_and_solvers() {
        let ctx = ComputeContext::cpu(2).expect("ctx");
        let eng = AnalysisEngine::new(ctx);

        let box2 = Domain::box_domain(vec![0.0, 0.0], vec![1.0, 1.0]).expect("box");
        let mc = eng
            .monte_carlo_integrate(&box2, |p| Ok(p[0] + p[1]), 4096, 7)
            .expect("mc");
        assert!((mc - 1.0).abs() < 0.03, "got {mc}");

        let lap = eng
            .laplacian_fd(|p| Ok(p[0] * p[0] + 3.0 * p[1] * p[1]), &[1.0, -2.0], 1e-4)
            .expect("lap");
        assert!((lap - 8.0).abs() < 1e-5, "got {lap}");

        let div = eng
            .divergence_fd(|p| Ok(vec![2.0 * p[0], 5.0 * p[1]]), &[1.0, 2.0], 1e-4)
            .expect("div");
        assert!((div - 7.0).abs() < 1e-6, "got {div}");

        let (fp, _) = eng
            .fixed_point(|p| Ok(vec![p[0].cos()]), &[0.5], 1e-10, 200)
            .expect("fp");
        assert!((fp[0] - 0.739_085_133_2).abs() < 1e-8, "got {}", fp[0]);

        let (root, _) = eng
            .newton_1d(|x| Ok(x * x - 2.0), |x| Ok(2.0 * x), 1.5, 1e-12, 30)
            .expect("newton");
        assert!((root - core::f64::consts::SQRT_2).abs() < 1e-11, "got {root}");

        // Bisection & Secant for x^3 - x - 2 = 0 (root ≈ 1.5213797068045676)
        let cubic = |x: f64| Ok(x * x * x - x - 2.0);
        let (b_root, _) = bisection_1d(cubic, 1.0, 2.0, 1e-12, 100).unwrap();
        let (s_root, _) = secant_1d(cubic, 1.0, 2.0, 1e-12, 50).unwrap();
        assert!((b_root - s_root).abs() < 1e-11);
        assert!(cubic(b_root).unwrap().abs() < 1e-11);

        // Adaptive Simpson: ∫_0^pi sin(x) dx = 2.0, and ∫_0^1 4 / (1 + x^2) dx = pi
        let i_sin = adaptive_simpson_1d(|x| Ok(x.sin()), 0.0, core::f64::consts::PI, 1e-12, 16).unwrap();
        assert!((i_sin - 2.0).abs() < 1e-12, "got {i_sin}");
        let i_pi = adaptive_simpson_1d(|x| Ok(4.0 / (1.0 + x * x)), 0.0, 1.0, 1e-12, 16).unwrap();
        assert!((i_pi - core::f64::consts::PI).abs() < 1e-12, "got {i_pi}");
    }
}
