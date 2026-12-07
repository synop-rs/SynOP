//! Class `102` — `RandomizedSpectralEngine` (Halko-Martinsson-Tropp `randomized_svd` with
//! subspace power iterations, `randomized_eigh`, and Rademacher `hutchinson_trace` over any `LinearOperator`).

use synop_compute::{matmul_ex, ComputeContext};

use crate::linalg::exact::{EighResult, ExactDecompositionEngine, LinearOperator, SvdResult};
use crate::meta::{Tensor, TensorError, TensorResult};

/// Deterministic SplitMix64 PRNG for reproducible Gaussian / Rademacher sketches (zero external crates).
struct SketchRng(u64);

impl SketchRng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn next_uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }
    fn next_normal(&mut self) -> f64 {
        let u1 = self.next_uniform().max(1e-15);
        let u2 = self.next_uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * core::f64::consts::PI * u2).cos()
    }
    fn next_rademacher(&mut self) -> f32 {
        if (self.next_u64() & 1) == 0 { 1.0 } else { -1.0 }
    }
}

/// Randomized Spectral Engine (`torch.svd_lowrank` + matrix-free Hutchinson trace).
pub struct RandomizedSpectralEngine {
    pub oversampling: usize,
    pub power_iterations: usize,
    pub seed: u64,
}

impl Default for RandomizedSpectralEngine {
    fn default() -> Self {
        Self {
            oversampling: 8,
            power_iterations: 2,
            seed: 42,
        }
    }
}

impl RandomizedSpectralEngine {
    pub const fn new(oversampling: usize, power_iterations: usize, seed: u64) -> Self {
        Self {
            oversampling,
            power_iterations,
            seed,
        }
    }

    /// Halko-Martinsson-Tropp Randomized SVD (`A ≈ U_k diag(S_k) V_k^T`) over any [`LinearOperator`].
    /// Runs matrix-operator products directly on `ctx` (CPU or RTX 6000 Ada GPU)!
    pub fn randomized_svd(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        target_rank: usize,
    ) -> TensorResult<SvdResult> {
        let (m, n) = op.shape();
        let k = target_rank.min(m).min(n);
        if k == 0 {
            return Err(TensorError::InvalidArgument("randomized_svd target_rank must be > 0"));
        }
        let l = (k + self.oversampling).min(m).min(n);
        let mut rng = SketchRng::new(self.seed);
        let omega_data: Vec<f32> = (0..(n * l)).map(|_| rng.next_normal() as f32).collect();
        let omega = Tensor::from_f32(ctx, &[n as i64, l as i64], &omega_data)?;

        let exact = ExactDecompositionEngine::new();
        // Stage A: Range finder Y = A @ Omega with QR-stabilized power iterations
        let y = op.matmat(ctx, &omega)?;
        let mut q = exact.qr(ctx, &y, false)?.q;
        for _ in 0..self.power_iterations {
            let z = op.rmatmat(ctx, &q)?;
            let qz = exact.qr(ctx, &z, false)?.q;
            let y2 = op.matmat(ctx, &qz)?;
            q = exact.qr(ctx, &y2, false)?.q;
        }

        // Stage B: Small projected matrix B = Q^T @ A  (l x n) = (A^T @ Q)^T
        let bt = op.rmatmat(ctx, &q)?; // [n, l]
        let b = bt.transpose(ctx, 0, 1)?; // [l, n]
        let b_svd = exact.svd(ctx, &b, false)?;

        // Lift U = Q @ U_b ([m, l] @ [l, l] -> [m, l]) and truncate to top-k!
        let u_full = Tensor::from_dense(matmul_ex(
            ctx,
            q.as_dense(),
            b_svd.u.as_dense(),
            false,
            false,
        )?);
        let u_v = u_full.to_f32_vec(ctx)?;
        let s_v = b_svd.s.to_f32_vec(ctx)?;
        let vt_v = b_svd.vt.to_f32_vec(ctx)?;
        let l_eff = s_v.len();

        let mut u_k = vec![0.0f32; m * k];
        for r in 0..m {
            for c in 0..k {
                u_k[r * k + c] = u_v[r * l_eff + c];
            }
        }
        let s_k = s_v[..k].to_vec();
        let vt_k = vt_v[..(k * n)].to_vec();

        Ok(SvdResult {
            u: Tensor::from_f32(ctx, &[m as i64, k as i64], &u_k)?,
            s: Tensor::from_f32(ctx, &[k as i64], &s_k)?,
            vt: Tensor::from_f32(ctx, &[k as i64, n as i64], &vt_k)?,
        })
    }

    /// Randomized top-k symmetric eigendecomposition over a symmetric [`LinearOperator`].
    pub fn randomized_eigh(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        target_rank: usize,
    ) -> TensorResult<EighResult> {
        let (n, n2) = op.shape();
        if n != n2 {
            return Err(TensorError::ShapeMismatch("randomized_eigh requires square operator".into()));
        }
        let k = target_rank.min(n);
        let l = (k + self.oversampling).min(n);
        let mut rng = SketchRng::new(self.seed);
        let omega_data: Vec<f32> = (0..(n * l)).map(|_| rng.next_normal() as f32).collect();
        let omega = Tensor::from_f32(ctx, &[n as i64, l as i64], &omega_data)?;
        let exact = ExactDecompositionEngine::new();
        let mut q = exact.qr(ctx, &op.matmat(ctx, &omega)?, false)?.q;
        for _ in 0..self.power_iterations {
            q = exact.qr(ctx, &op.matmat(ctx, &q)?, false)?.q;
        }
        // Small symmetric Rayleigh quotient T = Q^T A Q ([l, l])
        let aq = op.matmat(ctx, &q)?;
        let t_mat = Tensor::from_dense(matmul_ex(ctx, q.as_dense(), aq.as_dense(), true, false)?);
        let eig = exact.eigh(ctx, &t_mat)?;
        let v_full = Tensor::from_dense(matmul_ex(
            ctx,
            q.as_dense(),
            eig.eigenvectors.as_dense(),
            false,
            false,
        )?);
        // Take largest k eigenvalues (at the end of ascending array)
        let w_all = eig.eigenvalues.to_f32_vec(ctx)?;
        let v_all = v_full.to_f32_vec(ctx)?;
        let start = l - k;
        let w_k = w_all[start..l].to_vec();
        let mut v_k = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                v_k[r * k + c] = v_all[r * l + (start + c)];
            }
        }
        Ok(EighResult {
            eigenvalues: Tensor::from_f32(ctx, &[k as i64], &w_k)?,
            eigenvectors: Tensor::from_f32(ctx, &[n as i64, k as i64], &v_k)?,
        })
    }

    /// Matrix-free Rademacher Hutchinson trace estimator `tr(A) ≈ (1/S) Σ z_i^T A z_i`
    /// (works directly on Layer 3a `HvpLinearOperator` to estimate Hessian trace!).
    pub fn hutchinson_trace(
        &self,
        ctx: &ComputeContext,
        op: &dyn LinearOperator,
        num_samples: usize,
    ) -> TensorResult<f64> {
        let (n, n2) = op.shape();
        if n != n2 || num_samples == 0 {
            return Err(TensorError::InvalidArgument("hutchinson_trace requires square op and samples > 0"));
        }
        let mut rng = SketchRng::new(self.seed);
        let mut acc = 0.0f64;
        for _ in 0..num_samples {
            let z: Vec<f32> = (0..n).map(|_| rng.next_rademacher()).collect();
            let z_t = Tensor::from_f32(ctx, &[n as i64], &z)?;
            let az = op.matvec(ctx, &z_t)?.to_f64_vec(ctx)?;
            let sample: f64 = z.iter().zip(az.iter()).map(|(&zi, &azi)| (zi as f64) * azi).sum();
            acc += sample;
        }
        Ok(acc / (num_samples as f64))
    }
}
