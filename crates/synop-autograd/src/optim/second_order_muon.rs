use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};

use super::validate_finite_grads;

// ============================================================================
// 11. Muon Optimizer (Newton-Schulz Orthogonalized Momentum — Jordan / Kimi 2025)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct MuonConfig {
    pub lr: f32,
    pub momentum: f32,
    pub nesterov: bool,
    pub ns_steps: usize,
    pub weight_decay: f32,
    pub eps: f32,
    /// When true, applies Moonshot/Kimi aspect-ratio RMS scaling `sqrt(max(1, rows / cols))`.
    pub match_rms_scale: bool,
}

impl Default for MuonConfig {
    fn default() -> Self {
        Self {
            lr: 2e-2,
            momentum: 0.95,
            nesterov: true,
            ns_steps: 5,
            weight_decay: 1e-2,
            eps: 1e-7,
            match_rms_scale: true,
        }
    }
}

/// Quintic Newton-Schulz orthogonalization (`a=3.4445, b=-4.7750, c=2.0315`) mapping any
/// 2D momentum matrix `G` to its approximate polar factor `U V^T`.
pub fn muon_newton_schulz_5(g: &[f32], rows: usize, cols: usize, steps: usize, eps: f32) -> Vec<f32> {
    const A: f64 = 3.4445;
    const B: f64 = -4.7750;
    const C: f64 = 2.0315;
    let transpose = rows > cols;
    let (r, c) = if transpose { (cols, rows) } else { (rows, cols) };
    let mut x = vec![0.0f64; r * c];
    let mut frob_sq = 0.0f64;
    for i in 0..rows {
        for j in 0..cols {
            let v = g[i * cols + j] as f64;
            frob_sq += v * v;
            if transpose {
                x[j * rows + i] = v;
            } else {
                x[i * cols + j] = v;
            }
        }
    }
    let inv_norm = 1.0 / (frob_sq.sqrt() + eps as f64);
    for v in x.iter_mut() {
        *v *= inv_norm;
    }

    let mut a_mat = vec![0.0f64; r * r];
    let mut b_mat = vec![0.0f64; r * r];
    let mut x_next = vec![0.0f64; r * c];
    for _ in 0..steps.max(1) {
        for i in 0..r {
            for j in 0..r {
                let mut sum = 0.0f64;
                for k in 0..c {
                    sum += x[i * c + k] * x[j * c + k];
                }
                a_mat[i * r + j] = sum;
            }
        }
        for i in 0..r {
            for j in 0..r {
                let mut a2 = 0.0f64;
                for k in 0..r {
                    a2 += a_mat[i * r + k] * a_mat[k * r + j];
                }
                b_mat[i * r + j] = B * a_mat[i * r + j] + C * a2;
            }
        }
        for i in 0..r {
            for j in 0..c {
                let mut sum = A * x[i * c + j];
                for k in 0..r {
                    sum += b_mat[i * r + k] * x[k * c + j];
                }
                x_next[i * c + j] = sum;
            }
        }
        core::mem::swap(&mut x, &mut x_next);
    }

    let mut out = vec![0.0f32; rows * cols];
    for i in 0..rows {
        for j in 0..cols {
            out[i * cols + j] = if transpose {
                x[j * rows + i] as f32
            } else {
                x[i * cols + j] as f32
            };
        }
    }
    out
}

/// Muon optimizer: applies Newton-Schulz orthogonalized momentum updates to 2D+ weight matrices
/// and standard Nesterov momentum to 1D biases/norms.
pub struct Muon {
    pub cfg: MuonConfig,
    step_count: u64,
    momentum_bufs: Vec<Vec<f32>>,
}

impl Muon {
    pub fn new(cfg: MuonConfig) -> Self {
        Self {
            cfg,
            step_count: 0,
            momentum_bufs: Vec::new(),
        }
    }

    pub fn step_params(
        &mut self,
        ctx: &ComputeContext,
        params: &mut [&mut DenseTensor],
        grads: &[&DenseTensor],
    ) -> ComputeResult<()> {
        if params.len() != grads.len() {
            return Err(synop_compute::ComputeError::InvalidArgument(
                "Muon::step_params: params/grads length mismatch",
            ));
        }
        // NumericFirewall: validate every incoming gradient BEFORE mutating any weights or momentum.
        validate_finite_grads(grads)?;
        let mut g_vecs = Vec::with_capacity(grads.len());
        for g in grads {
            let gv = g.to_vec::<f32>(ctx)?;
            synop_dtype::validate_slice_f32(&gv).map_err(|_| {
                ComputeError::InvalidArgument(
                    "Muon::step_params: non-finite gradient (NaN/Inf) rejected before weight update",
                )
            })?;
            g_vecs.push(gv);
        }

        self.step_count += 1;
        if self.momentum_bufs.len() != params.len() {
            self.momentum_bufs = params
                .iter()
                .map(|p| vec![0.0f32; p.numel()])
                .collect();
        }

        let lr = self.cfg.lr;
        let mu = self.cfg.momentum;
        let wd = self.cfg.weight_decay;

        for idx in 0..params.len() {
            let p_ref = &params[idx];
            let r = p_ref.rank();
            let dims = p_ref.dims();
            let i64_d: Vec<i64> = dims[..r].iter().map(|&d| d as i64).collect();
            let mut p_vec = p_ref.to_vec::<f32>(ctx)?;
            let g_vec = &g_vecs[idx];
            let buf = &mut self.momentum_bufs[idx];

            for i in 0..p_vec.len() {
                buf[i] = mu * buf[i] + g_vec[i];
            }
            let upd_in: Vec<f32> = if self.cfg.nesterov {
                g_vec.iter().zip(buf.iter()).map(|(&g, &b)| g + mu * b).collect()
            } else {
                buf.clone()
            };

            let step_dir = if r >= 2 && dims[0] > 1 && (p_vec.len() / dims[0]) > 1 {
                let rows = dims[0];
                let cols = p_vec.len() / rows;
                let mut orth = muon_newton_schulz_5(&upd_in, rows, cols, self.cfg.ns_steps, self.cfg.eps);
                if self.cfg.match_rms_scale {
                    let scale = ((rows as f32) / (cols as f32)).max(1.0).sqrt();
                    for v in orth.iter_mut() {
                        *v *= scale;
                    }
                }
                orth
            } else {
                // 1D parameters fall back to RMS-normalized Nesterov momentum.
                let rms = (upd_in.iter().map(|&v| (v as f64) * (v as f64)).sum::<f64>()
                    / (upd_in.len().max(1) as f64))
                    .sqrt() as f32
                    + self.cfg.eps;
                upd_in.into_iter().map(|v| v / rms).collect()
            };

            for i in 0..p_vec.len() {
                if wd > 0.0 {
                    p_vec[i] *= 1.0 - lr * wd;
                }
                p_vec[i] -= lr * step_dir[i];
            }
            *params[idx] = DenseTensor::from_f32_slice(ctx, &i64_d, &p_vec)?;
        }
        Ok(())
    }

    pub const fn step_count(&self) -> u64 {
        self.step_count
    }
}

// ============================================================================
// 12. L-BFGS Quasi-Newton 2nd-Order Optimizer (Two-Loop Recursion + Armijo)
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct LbfgsConfig {
    pub lr: f64,
    pub history_size: usize,
    pub max_line_search: usize,
    pub c1_armijo: f64,
    pub tol_grad: f64,
}

impl Default for LbfgsConfig {
    fn default() -> Self {
        Self {
            lr: 1.0,
            history_size: 10,
            max_line_search: 20,
            c1_armijo: 1e-4,
            tol_grad: 1e-7,
        }
    }
}

/// Limited-memory BFGS quasi-Newton optimizer using Nocedal-Wright Two-Loop Recursion and
/// Armijo backtracking line search — essential for PINNs, neural ODEs, and scientific PDEs.
pub struct Lbfgs {
    pub cfg: LbfgsConfig,
    s_hist: Vec<Vec<f64>>,
    y_hist: Vec<Vec<f64>>,
    rho_hist: Vec<f64>,
}

impl Lbfgs {
    pub fn new(cfg: LbfgsConfig) -> Self {
        Self {
            cfg,
            s_hist: Vec::new(),
            y_hist: Vec::new(),
            rho_hist: Vec::new(),
        }
    }

    pub fn reset(&mut self) {
        self.s_hist.clear();
        self.y_hist.clear();
        self.rho_hist.clear();
    }

    #[inline]
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        a.iter().zip(b.iter()).map(|(&x, &y)| x * y).sum()
    }

    /// Computes search direction `p = -H_k * g` via Two-Loop Recursion.
    fn two_loop_direction(&self, g: &[f64]) -> Vec<f64> {
        let m = self.s_hist.len();
        let mut q = g.to_vec();
        let mut alphas = vec![0.0f64; m];
        for i in (0..m).rev() {
            let a = self.rho_hist[i] * Self::dot(&self.s_hist[i], &q);
            alphas[i] = a;
            for (qj, &yj) in q.iter_mut().zip(self.y_hist[i].iter()) {
                *qj -= a * yj;
            }
        }
        let gamma = if m > 0 {
            let sy = Self::dot(&self.s_hist[m - 1], &self.y_hist[m - 1]);
            let yy = Self::dot(&self.y_hist[m - 1], &self.y_hist[m - 1]).max(1e-30);
            sy / yy
        } else {
            1.0
        };
        let mut r: Vec<f64> = q.into_iter().map(|v| gamma * v).collect();
        for i in 0..m {
            let beta = self.rho_hist[i] * Self::dot(&self.y_hist[i], &r);
            let diff = alphas[i] - beta;
            for (rj, &sj) in r.iter_mut().zip(self.s_hist[i].iter()) {
                *rj += sj * diff;
            }
        }
        for v in r.iter_mut() {
            *v = -*v;
        }
        r
    }

    /// Performs one L-BFGS iteration given a closure returning `(loss, grad)` at parameter vector `x`.
    /// Returns the updated `(loss, grad_norm)`.
    ///
    /// NumericFirewall: rejects non-finite `(loss, grad)` evaluations without mutating `x` or
    /// corrupting curvature history.
    pub fn step_closure<F>(&mut self, x: &mut [f64], mut eval: F) -> (f64, f64)
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
    {
        let (f0, g0) = eval(x);
        if !f0.is_finite() || g0.len() != x.len() || synop_dtype::validate_slice_f64(&g0).is_err() {
            return (f0, f64::NAN);
        }
        let g_norm = Self::dot(&g0, &g0).sqrt();
        if !g_norm.is_finite() || g_norm <= self.cfg.tol_grad {
            return (f0, g_norm);
        }

        let mut dir = self.two_loop_direction(&g0);
        let mut dg = Self::dot(&dir, &g0);
        if !dg.is_finite() || dg >= 0.0 || synop_dtype::validate_slice_f64(&dir).is_err() {
            // Reset to steepest descent if curvature broke positive-definiteness.
            self.reset();
            dir = g0.iter().map(|&v| -v).collect();
            dg = -Self::dot(&g0, &g0);
        }

        let mut step = if self.s_hist.is_empty() {
            (self.cfg.lr / g_norm.max(1.0)).min(self.cfg.lr)
        } else {
            self.cfg.lr
        };
        let mut x_cand = vec![0.0f64; x.len()];
        let mut accepted: Option<(Vec<f64>, f64, Vec<f64>)> = None;

        for _ in 0..self.cfg.max_line_search {
            for i in 0..x.len() {
                x_cand[i] = x[i] + step * dir[i];
            }
            if synop_dtype::validate_slice_f64(&x_cand).is_err() {
                step *= 0.5;
                continue;
            }
            let (fc, gc) = eval(&x_cand);
            let finite = fc.is_finite()
                && gc.len() == x.len()
                && synop_dtype::validate_slice_f64(&gc).is_ok();
            if finite && fc <= f0 + self.cfg.c1_armijo * step * dg {
                accepted = Some((x_cand.clone(), fc, gc));
                break;
            }
            if finite {
                accepted = Some((x_cand.clone(), fc, gc));
            }
            step *= 0.5;
        }

        let Some((x_next, f_new, g_new)) = accepted else {
            return (f0, g_norm);
        };

        let s: Vec<f64> = x_next.iter().zip(x.iter()).map(|(&xn, &xo)| xn - xo).collect();
        let y: Vec<f64> = g_new.iter().zip(g0.iter()).map(|(&gn, &go)| gn - go).collect();
        x.copy_from_slice(&x_next);

        let sy = Self::dot(&s, &y);
        if sy.is_finite() && sy > 1e-14 {
            if self.s_hist.len() == self.cfg.history_size.max(1) {
                self.s_hist.remove(0);
                self.y_hist.remove(0);
                self.rho_hist.remove(0);
            }
            self.s_hist.push(s);
            self.y_hist.push(y);
            self.rho_hist.push(1.0 / sy);
        }
        let gn = Self::dot(&g_new, &g_new).sqrt();
        (f_new, gn)
    }

    /// Fallible variant of [`Lbfgs::step_closure`] returning `Err(ComputeError::InvalidArgument)`
    /// if the initial loss/gradient or all line-search candidates are non-finite.
    pub fn try_step_closure<F>(&mut self, x: &mut [f64], mut eval: F) -> ComputeResult<(f64, f64)>
    where
        F: FnMut(&[f64]) -> (f64, Vec<f64>),
    {
        if synop_dtype::validate_slice_f64(x).is_err() {
            return Err(ComputeError::InvalidArgument(
                "Lbfgs::try_step_closure: non-finite parameter vector (NaN/Inf)",
            ));
        }
        let (f_new, gn) = self.step_closure(x, &mut eval);
        if !f_new.is_finite() || !gn.is_finite() {
            return Err(ComputeError::InvalidArgument(
                "Lbfgs::try_step_closure: non-finite loss or gradient (NaN/Inf) rejected",
            ));
        }
        Ok((f_new, gn))
    }
}
