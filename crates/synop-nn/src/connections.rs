//! Pillar 1 — Unified `Connections` (Residual Highway) SPI (`synop-nn::connections`):
//! Abstracts residual stream propagation beyond fixed `x + F(x)` into an open, composable SPI:
//! - [`StandardResidual`]: Classic single-stream `x + F(x)`.
//! - [`HyperConnection`] (HC): Unconstrained `n`-branch widened residual stream `[B, T, n, D]`.
//! - [`ManifoldHyperConnection`] (mHC): Projects branch mixing matrices onto the Birkhoff polytope
//!   (doubly stochastic matrices: `H_ij >= 0`, row sums = 1, col sums = 1) via open [`BirkhoffProjector`] SPI:
//!   - [`SinkhornKnoppProjector`] (DeepSeek-V4 mHC): iterative Sinkhorn-Knopp scaling.
//!   - [`RaonHelmertRadialProjector`] (KRAFTON Raon mHC): **zero-iteration closed-form exact solution**
//!     using the orthogonal Helmert basis `Q` (`Q^T 1 = 0`, `Q^T Q = I`), `E = Q Z Q^T`, interior
//!     center `B = 0.5*(I + (1/n) 11^T)`, radial shrinkage `Phi = B + E / (1 + rho)`, and convex
//!     identity blend `H = (1 - gamma) I + gamma Phi` (`gamma = sigmoid(eta)`).
//! - [`GatedResidualConnection`] (GR — Qwen3.8-Next / Qwen4): `n`-branch (default 4) widened
//!   residual stream with input-dependent dynamic branch gating.
//! - [`AttentionResidualConnection`] & [`BlockAttentionResidualConnection`] (Full / Block AttnRes —
//!   Moonshot Kimi K3): depth-wise softmax attention over prior layer/block representations with a
//!   lightweight learned pseudo-query `w_l`, eliminating PreNorm dilution (`O(N_blocks)` memory for Block AttnRes).

use std::sync::Arc;

use synop_compute::{
    add, mhc_branch_mix_fwd, ComputeContext, ComputeError, ComputeResult, DenseTensor,
};

use crate::layers::{Linear, SplitMix64};

// ============================================================================
// 1. Residual Stream State Container
// ============================================================================

/// Carries the residual state across depth for any [`ResidualConnection`] implementation.
pub enum ResidualStreamState {
    /// Standard single-branch `[B, T, D]`.
    Single(DenseTensor),
    /// Widened `n`-branch stream `[B, T, n, D]` (HC, mHC-Sinkhorn, mHC-Raon, GatedResidual).
    MultiBranch {
        streams: DenseTensor,
        batch: usize,
        seq_len: usize,
        num_branches: usize,
        d_model: usize,
    },
    /// Depth-wise history for Full AttnRes (`block_size = 1`) and Block AttnRes (`block_size > 1`).
    DepthHistory {
        current: DenseTensor,
        /// Completed block/layer summary tensors, each `[B, T, D]`.
        block_summaries: Vec<DenseTensor>,
        /// Running sum inside the currently open block (for Block AttnRes).
        partial_block: Option<DenseTensor>,
        layers_in_current_block: usize,
        block_size: usize,
    },
}

impl ResidualStreamState {
    /// Initializes a single-branch state from `[B, T, D]`.
    pub fn single(x: DenseTensor) -> Self {
        Self::Single(x)
    }

    /// Initializes an `n`-branch widened state `[B, T, n, D]` by replicating `x[B, T, D]` across all branches.
    pub fn init_multi_branch(
        ctx: &ComputeContext,
        x: &DenseTensor,
        num_branches: usize,
    ) -> ComputeResult<Self> {
        if x.rank() != 3 || num_branches == 0 {
            return Err(ComputeError::InvalidArgument(
                "init_multi_branch expects 3D [B, T, D] and num_branches >= 1",
            ));
        }
        let (b, t, d) = (x.dims()[0], x.dims()[1], x.dims()[2]);
        let xv = x.to_f32_vec(ctx)?;
        let mut mv = Vec::with_capacity(b * t * num_branches * d);
        for tok in 0..(b * t) {
            let slice = &xv[tok * d..(tok + 1) * d];
            for _ in 0..num_branches {
                mv.extend_from_slice(slice);
            }
        }
        let streams = DenseTensor::from_f32_slice(
            ctx,
            &[(b * t) as i64, num_branches as i64, d as i64],
            &mv,
        )?;
        Ok(Self::MultiBranch {
            streams,
            batch: b,
            seq_len: t,
            num_branches,
            d_model: d,
        })
    }

    /// Initializes a depth-history state for Full AttnRes (`block_size = 1`) or Block AttnRes (`block_size >= 2`).
    pub fn init_depth_history(
        ctx: &ComputeContext,
        embedding: &DenseTensor,
        block_size: usize,
    ) -> ComputeResult<Self> {
        if embedding.rank() != 3 || block_size == 0 {
            return Err(ComputeError::InvalidArgument(
                "init_depth_history expects 3D [B, T, D] and block_size >= 1",
            ));
        }
        let b = embedding.dims()[0] as i64;
        let t = embedding.dims()[1] as i64;
        let d = embedding.dims()[2] as i64;
        let v = embedding.to_f32_vec(ctx)?;
        let cur = DenseTensor::from_f32_slice(ctx, &[b, t, d], &v)?;
        let b0 = DenseTensor::from_f32_slice(ctx, &[b, t, d], &v)?;
        Ok(Self::DepthHistory {
            current: cur,
            block_summaries: vec![b0],
            partial_block: None,
            layers_in_current_block: 0,
            block_size,
        })
    }
}

// ============================================================================
// 2. Open Birkhoff Polytope Projector SPI (DeepSeek Sinkhorn vs KRAFTON Raon)
// ============================================================================

/// Open SPI projecting unconstrained learnable parameters onto the Birkhoff polytope
/// (doubly stochastic `n x n` matrices: `H_ij >= 0`, `sum_j H_ij = 1`, `sum_i H_ij = 1`).
pub trait BirkhoffProjector: Send + Sync {
    fn method_name(&self) -> &'static str;
    fn num_branches(&self) -> usize;
    fn param_len(&self) -> usize;
    /// Produces the `n x n` row-major doubly stochastic matrix `H`.
    fn project(&self, params: &[f32]) -> ComputeResult<Vec<f32>>;
}

/// DeepSeek-V4 mHC iterative Sinkhorn-Knopp projection (`exp(M)` -> alternating row/col normalization).
pub struct SinkhornKnoppProjector {
    num_branches: usize,
    iters: usize,
}

impl SinkhornKnoppProjector {
    pub fn new(num_branches: usize, iters: usize) -> ComputeResult<Self> {
        if num_branches == 0 || iters == 0 {
            return Err(ComputeError::InvalidArgument(
                "SinkhornKnoppProjector requires num_branches >= 1 and iters >= 1",
            ));
        }
        Ok(Self {
            num_branches,
            iters,
        })
    }
}

impl BirkhoffProjector for SinkhornKnoppProjector {
    fn method_name(&self) -> &'static str {
        "mhc_sinkhorn_knopp"
    }

    fn num_branches(&self) -> usize {
        self.num_branches
    }

    fn param_len(&self) -> usize {
        self.num_branches * self.num_branches
    }

    fn project(&self, params: &[f32]) -> ComputeResult<Vec<f32>> {
        let n = self.num_branches;
        if params.len() != n * n {
            return Err(ComputeError::InvalidArgument(
                "SinkhornKnoppProjector expects n*n params",
            ));
        }
        // Stabilized exp: subtract max logit first.
        let max_v = params.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut m: Vec<f32> = params.iter().map(|&x| (x - max_v).exp().max(1e-12)).collect();
        for _ in 0..self.iters {
            // Row normalize
            for i in 0..n {
                let s: f32 = (0..n).map(|j| m[i * n + j]).sum();
                let inv = 1.0 / s.max(1e-12);
                for j in 0..n {
                    m[i * n + j] *= inv;
                }
            }
            // Column normalize
            for j in 0..n {
                let s: f32 = (0..n).map(|i| m[i * n + j]).sum();
                let inv = 1.0 / s.max(1e-12);
                for i in 0..n {
                    m[i * n + j] *= inv;
                }
            }
        }
        Ok(m)
    }
}

/// Builds the exact orthogonal Helmert basis `Q` of shape `[n, n - 1]` (row-major) satisfying:
/// `Q^T 1 = 0` and `Q^T Q = I_{n-1}`.
pub fn build_helmert_basis(n: usize) -> ComputeResult<Vec<f32>> {
    if n < 2 {
        return Err(ComputeError::InvalidArgument(
            "Helmert basis requires n >= 2 branches",
        ));
    }
    let cols = n - 1;
    let mut q = vec![0.0f32; n * cols];
    for c in 0..cols {
        let j = c + 1; // 1..=n-1
        let denom = ((j * (j + 1)) as f64).sqrt();
        let pos = (1.0 / denom) as f32;
        let neg = (-(j as f64) / denom) as f32;
        for r in 0..j {
            q[r * cols + c] = pos;
        }
        q[j * cols + c] = neg;
    }
    Ok(q)
}

/// KRAFTON Raon mHC: **zero-iteration closed-form exact Birkhoff polytope parameterization**
/// via orthogonal Helmert basis + radial shrinkage from interior center `B`:
/// 1. `E = Q Z Q^T` (`Z` is `(n-1) x (n-1)` learnable -> `E 1 = 0`, `1^T E = 0`)
/// 2. `B = 0.5 * (I + (1/n) 1 1^T)` (strictly positive interior doubly stochastic center)
/// 3. `rho = max(0, max_{i,j} (-E_{ij} / B_{ij}))`
/// 4. `Phi = B + E / (1 + rho)` (`Phi_{ij} >= B_{ij}/(1+rho) > 0`, row & col sums EXACTLY 1)
/// 5. `H = (1 - gamma) I + gamma Phi`, `gamma = sigmoid(eta)` (convex identity blend)
pub struct RaonHelmertRadialProjector {
    num_branches: usize,
    helmert_q: Vec<f32>,
    /// Default logit `eta` for `gamma = sigmoid(eta)` (can also be passed as the final element of `params`).
    eta: f32,
}

impl RaonHelmertRadialProjector {
    pub fn new(num_branches: usize, eta: f32) -> ComputeResult<Self> {
        let helmert_q = build_helmert_basis(num_branches)?;
        Ok(Self {
            num_branches,
            helmert_q,
            eta,
        })
    }

    pub fn helmert_q(&self) -> &[f32] {
        &self.helmert_q
    }

    pub fn eta(&self) -> f32 {
        self.eta
    }

    /// Computes `(H, Phi, E, rho, gamma)` for inspection/verification against the exact Raon formulas.
    pub fn project_detailed(
        &self,
        z_params: &[f32],
        eta_override: Option<f32>,
    ) -> ComputeResult<(Vec<f32>, Vec<f32>, Vec<f32>, f32, f32)> {
        let n = self.num_branches;
        let m = n - 1;
        if z_params.len() != m * m {
            return Err(ComputeError::InvalidArgument(
                "RaonHelmertRadialProjector expects (n-1)^2 parameters for Z",
            ));
        }

        // Step 1: T = Q[n, m] @ Z[m, m] -> [n, m]
        let mut qz = vec![0.0f32; n * m];
        for i in 0..n {
            for k in 0..m {
                let mut acc = 0.0f64;
                for p in 0..m {
                    acc += self.helmert_q[i * m + p] as f64 * z_params[p * m + k] as f64;
                }
                qz[i * m + k] = acc as f32;
            }
        }
        // Step 2: E = (QZ)[n, m] @ Q^T[m, n] -> [n, n] (exact zero row & column sums!)
        let mut e = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let mut acc = 0.0f64;
                for k in 0..m {
                    acc += qz[i * m + k] as f64 * self.helmert_q[j * m + k] as f64;
                }
                e[i * n + j] = acc as f32;
            }
        }

        // Step 3: Interior center B = 0.5 * (I + (1/n) 11^T)
        let inv_2n = 0.5f32 / n as f32;
        let mut b = vec![inv_2n; n * n];
        for i in 0..n {
            b[i * n + i] += 0.5;
        }

        // Step 4: Radial shrinkage factor rho = max(0, max_{i,j} (-E_ij / B_ij))
        let mut rho = 0.0f32;
        for idx in 0..(n * n) {
            let ratio = -e[idx] / b[idx];
            if ratio > rho {
                rho = ratio;
            }
        }
        let scale = 1.0f32 / (1.0f32 + rho);
        let mut phi = vec![0.0f32; n * n];
        for idx in 0..(n * n) {
            phi[idx] = b[idx] + e[idx] * scale;
        }

        // Step 5: Convex blend with identity: H = (1 - gamma) I + gamma Phi
        let eta = eta_override.unwrap_or(self.eta);
        let gamma = 1.0f32 / (1.0f32 + (-eta).exp());
        let mut h = vec![0.0f32; n * n];
        for i in 0..n {
            for j in 0..n {
                let eye = if i == j { 1.0f32 } else { 0.0f32 };
                h[i * n + j] = (1.0f32 - gamma) * eye + gamma * phi[i * n + j];
            }
        }
        Ok((h, phi, e, rho, gamma))
    }
}

impl BirkhoffProjector for RaonHelmertRadialProjector {
    fn method_name(&self) -> &'static str {
        "mhc_raon_helmert_radial"
    }

    fn num_branches(&self) -> usize {
        self.num_branches
    }

    fn param_len(&self) -> usize {
        (self.num_branches - 1) * (self.num_branches - 1)
    }

    fn project(&self, params: &[f32]) -> ComputeResult<Vec<f32>> {
        let (h, _, _, _, _) = self.project_detailed(params, None)?;
        Ok(h)
    }
}

// ============================================================================
// 3. Open `ResidualConnection` Trait (SPI) + 6 Implementations
// ============================================================================

/// Open SPI for any residual highway mechanism across depth.
pub trait ResidualConnection: Send + Sync {
    fn connection_name(&self) -> &'static str;
    fn num_branches(&self) -> usize;

    /// Extracts/aggregates the `[B, T, D]` input tensor to feed into the next Attention/MoE sublayer.
    fn prepare_sublayer_input(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor>;

    /// Merges the sublayer output `[B, T, D]` back into the residual highway state.
    fn merge_sublayer_output(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
        sublayer_out: &DenseTensor,
    ) -> ComputeResult<ResidualStreamState>;

    /// Collapses the residual stream to a single `[B, T, D]` tensor (e.g., before the final LM head).
    fn collapse_to_single(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor>;
}

/// 1. Classic single-stream residual: `x_{l+1} = x_l + F(x_l)`.
pub struct StandardResidual;

impl ResidualConnection for StandardResidual {
    fn connection_name(&self) -> &'static str {
        "standard_residual"
    }

    fn num_branches(&self) -> usize {
        1
    }

    fn prepare_sublayer_input(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        match state {
            ResidualStreamState::Single(x) => clone_tensor(ctx, x),
            _ => Err(ComputeError::InvalidArgument(
                "StandardResidual requires ResidualStreamState::Single",
            )),
        }
    }

    fn merge_sublayer_output(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
        sublayer_out: &DenseTensor,
    ) -> ComputeResult<ResidualStreamState> {
        match state {
            ResidualStreamState::Single(x) => Ok(ResidualStreamState::Single(add(ctx, x, sublayer_out)?)),
            _ => Err(ComputeError::InvalidArgument(
                "StandardResidual requires ResidualStreamState::Single",
            )),
        }
    }

    fn collapse_to_single(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        self.prepare_sublayer_input(ctx, state)
    }
}

/// 2. Unconstrained Hyper-Connections (HC): `n`-branch widened stream with learnable `(alpha_pre, H, beta_post)`.
pub struct HyperConnection {
    num_branches: usize,
    alpha_pre: Vec<f32>,
    h_unconstrained: Vec<f32>,
    beta_post: Vec<f32>,
}

impl HyperConnection {
    pub fn new(num_branches: usize, seed: u64) -> ComputeResult<Self> {
        if num_branches < 2 {
            return Err(ComputeError::InvalidArgument("HC requires num_branches >= 2"));
        }
        let mut rng = SplitMix64::new(seed);
        let alpha_pre = vec![1.0f32 / num_branches as f32; num_branches];
        let mut h = vec![0.0f32; num_branches * num_branches];
        for i in 0..num_branches {
            for j in 0..num_branches {
                let base = if i == j { 1.0 } else { 0.0 };
                h[i * num_branches + j] = base + (rng.next_f32_open() - 0.5) * 0.2;
            }
        }
        let beta_post = vec![1.0f32; num_branches];
        Ok(Self {
            num_branches,
            alpha_pre,
            h_unconstrained: h,
            beta_post,
        })
    }
}

impl ResidualConnection for HyperConnection {
    fn connection_name(&self) -> &'static str {
        "hyper_connection"
    }

    fn num_branches(&self) -> usize {
        self.num_branches
    }

    fn prepare_sublayer_input(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        weighted_reduce_branches(ctx, state, &self.alpha_pre)
    }

    fn merge_sublayer_output(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
        sublayer_out: &DenseTensor,
    ) -> ComputeResult<ResidualStreamState> {
        mix_multi_branch(ctx, state, sublayer_out, &self.h_unconstrained, &self.beta_post)
    }

    fn collapse_to_single(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        let uniform = vec![1.0f32 / self.num_branches as f32; self.num_branches];
        weighted_reduce_branches(ctx, state, &uniform)
    }
}

/// 3. Manifold-Constrained Hyper-Connections (mHC) parameterized by any [`BirkhoffProjector`] SPI
/// (DeepSeek-V4 [`SinkhornKnoppProjector`] OR KRAFTON [`RaonHelmertRadialProjector`]).
pub struct ManifoldHyperConnection {
    projector: Arc<dyn BirkhoffProjector>,
    /// Learnable pre-projection matrix parameters (`n*n` for Sinkhorn, `(n-1)^2` for Raon Helmert).
    raw_params: Vec<f32>,
    /// Non-negative simplex weights for reading sublayer input (`sum == 1`).
    alpha_pre_logits: Vec<f32>,
    /// Non-negative post weights (`sigmoid(beta_logits)`).
    beta_post_logits: Vec<f32>,
}

impl ManifoldHyperConnection {
    pub fn new(projector: Arc<dyn BirkhoffProjector>, raw_params: Vec<f32>) -> ComputeResult<Self> {
        let n = projector.num_branches();
        if raw_params.len() != projector.param_len() {
            return Err(ComputeError::InvalidArgument(
                "ManifoldHyperConnection raw_params length mismatch with BirkhoffProjector",
            ));
        }
        Ok(Self {
            projector,
            raw_params,
            alpha_pre_logits: vec![0.0f32; n],
            beta_post_logits: vec![0.0f32; n],
        })
    }

    pub fn new_raon_helmert(num_branches: usize, eta: f32, seed: u64) -> ComputeResult<Self> {
        let proj = Arc::new(RaonHelmertRadialProjector::new(num_branches, eta)?);
        let mut rng = SplitMix64::new(seed);
        let raw_params: Vec<f32> = (0..proj.param_len())
            .map(|_| (rng.next_f32_open() - 0.5) * 1.2)
            .collect();
        Self::new(proj, raw_params)
    }

    pub fn new_sinkhorn(num_branches: usize, iters: usize, seed: u64) -> ComputeResult<Self> {
        let proj = Arc::new(SinkhornKnoppProjector::new(num_branches, iters)?);
        let mut rng = SplitMix64::new(seed);
        let raw_params: Vec<f32> = (0..proj.param_len())
            .map(|_| (rng.next_f32_open() - 0.5) * 0.6)
            .collect();
        Self::new(proj, raw_params)
    }

    /// Returns the projected doubly stochastic `n x n` matrix `H`.
    pub fn mixing_matrix(&self) -> ComputeResult<Vec<f32>> {
        self.projector.project(&self.raw_params)
    }

    pub fn projector(&self) -> &Arc<dyn BirkhoffProjector> {
        &self.projector
    }
}

impl ResidualConnection for ManifoldHyperConnection {
    fn connection_name(&self) -> &'static str {
        self.projector.method_name()
    }

    fn num_branches(&self) -> usize {
        self.projector.num_branches()
    }

    fn prepare_sublayer_input(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        let alpha = softmax_vec(&self.alpha_pre_logits);
        weighted_reduce_branches(ctx, state, &alpha)
    }

    fn merge_sublayer_output(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
        sublayer_out: &DenseTensor,
    ) -> ComputeResult<ResidualStreamState> {
        let h = self.mixing_matrix()?;
        let beta: Vec<f32> = self
            .beta_post_logits
            .iter()
            .map(|&x| 2.0 / (1.0 + (-x).exp()))
            .collect();
        mix_multi_branch(ctx, state, sublayer_out, &h, &beta)
    }

    fn collapse_to_single(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        let uniform = vec![1.0f32 / self.num_branches() as f32; self.num_branches()];
        weighted_reduce_branches(ctx, state, &uniform)
    }
}

/// 4. Gated Residual (GR — Qwen3.8-Next / Qwen4): `n`-branch widened stream with input-dependent
/// per-token dynamic gates `g_t = sigmoid(W_g * sublayer_out)` modulating branch injection!
pub struct GatedResidualConnection {
    num_branches: usize,
    gate_proj: Linear,
    base_h: Vec<f32>,
}

impl GatedResidualConnection {
    pub fn new(
        ctx: &ComputeContext,
        d_model: usize,
        num_branches: usize,
        seed: u64,
    ) -> ComputeResult<Self> {
        if num_branches < 2 {
            return Err(ComputeError::InvalidArgument(
                "GatedResidualConnection requires num_branches >= 2",
            ));
        }
        let mut rng = SplitMix64::new(seed);
        let gate_proj = Linear::new_with_bias(ctx, d_model, num_branches, &mut rng)?;
        // Mildly smoothed doubly-stochastic base identity (`0.85 I + 0.15/n 11^T`).
        let mut base_h = vec![0.15f32 / num_branches as f32; num_branches * num_branches];
        for i in 0..num_branches {
            base_h[i * num_branches + i] += 0.85;
        }
        Ok(Self {
            num_branches,
            gate_proj,
            base_h,
        })
    }
}

impl ResidualConnection for GatedResidualConnection {
    fn connection_name(&self) -> &'static str {
        "gated_residual_qwen4"
    }

    fn num_branches(&self) -> usize {
        self.num_branches
    }

    fn prepare_sublayer_input(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        let uniform = vec![1.0f32 / self.num_branches as f32; self.num_branches];
        weighted_reduce_branches(ctx, state, &uniform)
    }

    fn merge_sublayer_output(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
        sublayer_out: &DenseTensor,
    ) -> ComputeResult<ResidualStreamState> {
        let ResidualStreamState::MultiBranch {
            streams,
            batch,
            seq_len,
            num_branches,
            d_model,
        } = state
        else {
            return Err(ComputeError::InvalidArgument(
                "GatedResidualConnection requires ResidualStreamState::MultiBranch",
            ));
        };
        let n_tok = batch * seq_len;
        let sub_2d = sublayer_out.reshape(&[n_tok as i64, *d_model as i64])?;
        // Per-token dynamic branch gates `[n_tok, n_branches]`.
        let gate_logits = self.gate_proj.forward_infer(ctx, &sub_2d)?.to_f32_vec(ctx)?;
        let s_v = streams.to_f32_vec(ctx)?;
        let so_v = sub_2d.to_f32_vec(ctx)?;
        let mut out_v = vec![0.0f32; n_tok * num_branches * d_model];
        for t in 0..n_tok {
            for b_out in 0..*num_branches {
                let g = 1.0f32 / (1.0f32 + (-gate_logits[t * num_branches + b_out]).exp());
                let dst = (t * num_branches + b_out) * d_model;
                for d in 0..*d_model {
                    let mut acc = g * so_v[t * d_model + d];
                    for b_in in 0..*num_branches {
                        acc += self.base_h[b_out * num_branches + b_in]
                            * s_v[(t * num_branches + b_in) * d_model + d];
                    }
                    out_v[dst + d] = acc;
                }
            }
        }
        let out_streams = DenseTensor::from_f32_slice(
            ctx,
            &[n_tok as i64, *num_branches as i64, *d_model as i64],
            &out_v,
        )?;
        Ok(ResidualStreamState::MultiBranch {
            streams: out_streams,
            batch: *batch,
            seq_len: *seq_len,
            num_branches: *num_branches,
            d_model: *d_model,
        })
    }

    fn collapse_to_single(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        self.prepare_sublayer_input(ctx, state)
    }
}

/// 5 & 6. Moonshot Kimi K3 **Attention Residuals** (`Full AttnRes` when `block_size = 1`,
/// `Block AttnRes` when `block_size >= 2`):
/// Replaces fixed-weight additive accumulation with **depth-wise softmax attention** over prior
/// layer/block representations using a lightweight learned pseudo-query `w_l in R^D`:
/// `h_l = sum_i softmax_i(<w_l, RMSNorm(v_i)> / sqrt(D)) * v_i`.
pub struct AttentionResidualConnection {
    pseudo_query: Vec<f32>,
    d_model: usize,
    block_mode: bool,
}

impl AttentionResidualConnection {
    pub fn full_attn_res(d_model: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let pseudo_query = (0..d_model)
            .map(|_| (rng.next_f32_open() - 0.5) * 0.2)
            .collect();
        Self {
            pseudo_query,
            d_model,
            block_mode: false,
        }
    }

    pub fn block_attn_res(d_model: usize, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        let pseudo_query = (0..d_model)
            .map(|_| (rng.next_f32_open() - 0.5) * 0.2)
            .collect();
        Self {
            pseudo_query,
            d_model,
            block_mode: true,
        }
    }

    /// Computes depth-wise softmax attention over `candidates` (`[B, T, D]` each) and returns
    /// `(aggregated[B, T, D], mean_depth_weights[num_candidates])`.
    pub fn attend_over_depth(
        &self,
        ctx: &ComputeContext,
        candidates: &[&DenseTensor],
    ) -> ComputeResult<(DenseTensor, Vec<f32>)> {
        if candidates.is_empty() {
            return Err(ComputeError::InvalidArgument(
                "AttnRes requires >= 1 depth candidate",
            ));
        }
        let dims = candidates[0].dims();
        let (b, t, d) = (dims[0], dims[1], dims[2]);
        if d != self.d_model {
            return Err(ComputeError::InvalidArgument("AttnRes d_model mismatch"));
        }
        let n_tok = b * t;
        let n_cand = candidates.len();
        let mut cand_vecs = Vec::with_capacity(n_cand);
        for c in candidates {
            cand_vecs.push(c.to_f32_vec(ctx)?);
        }

        let inv_sqrt_d = 1.0f32 / (d as f32).sqrt();
        let mut out_v = vec![0.0f32; n_tok * d];
        let mut mean_alpha = vec![0.0f32; n_cand];

        for tok in 0..n_tok {
            let off = tok * d;
            let mut logits = vec![0.0f32; n_cand];
            let mut max_l = f32::NEG_INFINITY;
            for c_idx in 0..n_cand {
                let v = &cand_vecs[c_idx][off..off + d];
                // RMSNorm(v) before pseudo-query inner product for depth scale invariance!
                let rms = (v.iter().map(|&x| x * x).sum::<f32>() / d as f32 + 1e-6).sqrt();
                let mut dot = 0.0f32;
                for di in 0..d {
                    dot += self.pseudo_query[di] * (v[di] / rms);
                }
                let s = dot * inv_sqrt_d;
                logits[c_idx] = s;
                max_l = max_l.max(s);
            }
            let mut sum_e = 0.0f32;
            for l in &mut logits {
                *l = (*l - max_l).exp();
                sum_e += *l;
            }
            for c_idx in 0..n_cand {
                let a = logits[c_idx] / sum_e;
                mean_alpha[c_idx] += a / n_tok as f32;
                let v = &cand_vecs[c_idx][off..off + d];
                for di in 0..d {
                    out_v[off + di] += a * v[di];
                }
            }
        }

        let out_t = DenseTensor::from_f32_slice(ctx, &[b as i64, t as i64, d as i64], &out_v)?;
        Ok((out_t, mean_alpha))
    }
}

impl ResidualConnection for AttentionResidualConnection {
    fn connection_name(&self) -> &'static str {
        if self.block_mode {
            "block_attention_residual_kimi"
        } else {
            "full_attention_residual_kimi"
        }
    }

    fn num_branches(&self) -> usize {
        1
    }

    fn prepare_sublayer_input(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        let ResidualStreamState::DepthHistory {
            block_summaries,
            partial_block,
            ..
        } = state
        else {
            return Err(ComputeError::InvalidArgument(
                "AttentionResidualConnection requires ResidualStreamState::DepthHistory",
            ));
        };
        let mut cands: Vec<&DenseTensor> = block_summaries.iter().collect();
        if let Some(pb) = partial_block.as_ref() {
            cands.push(pb);
        }
        let (agg, _) = self.attend_over_depth(ctx, &cands)?;
        Ok(agg)
    }

    fn merge_sublayer_output(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
        sublayer_out: &DenseTensor,
    ) -> ComputeResult<ResidualStreamState> {
        let ResidualStreamState::DepthHistory {
            block_summaries,
            partial_block,
            layers_in_current_block,
            block_size,
            ..
        } = state
        else {
            return Err(ComputeError::InvalidArgument(
                "AttentionResidualConnection requires ResidualStreamState::DepthHistory",
            ));
        };

        let mut next_summaries = Vec::with_capacity(block_summaries.len() + 1);
        for s in block_summaries {
            next_summaries.push(clone_tensor(ctx, s)?);
        }

        let next_partial = match partial_block {
            Some(pb) => add(ctx, pb, sublayer_out)?,
            None => clone_tensor(ctx, sublayer_out)?,
        };
        let next_count = layers_in_current_block + 1;
        let current = clone_tensor(ctx, &next_partial)?;

        if next_count >= *block_size {
            // Seal completed block summary (keeps depth memory bounded at `O(N_blocks)`!).
            next_summaries.push(next_partial);
            Ok(ResidualStreamState::DepthHistory {
                current,
                block_summaries: next_summaries,
                partial_block: None,
                layers_in_current_block: 0,
                block_size: *block_size,
            })
        } else {
            Ok(ResidualStreamState::DepthHistory {
                current,
                block_summaries: next_summaries,
                partial_block: Some(next_partial),
                layers_in_current_block: next_count,
                block_size: *block_size,
            })
        }
    }

    fn collapse_to_single(
        &self,
        ctx: &ComputeContext,
        state: &ResidualStreamState,
    ) -> ComputeResult<DenseTensor> {
        self.prepare_sublayer_input(ctx, state)
    }
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn clone_tensor(ctx: &ComputeContext, x: &DenseTensor) -> ComputeResult<DenseTensor> {
    let shape: Vec<i64> = x.dims()[..x.rank()].iter().map(|&d| d as i64).collect();
    let v = x.to_f32_vec(ctx)?;
    DenseTensor::from_f32_slice(ctx, &shape, &v)
}

fn softmax_vec(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let exps: Vec<f32> = logits.iter().map(|&x| (x - m).exp()).collect();
    let s: f32 = exps.iter().sum();
    exps.into_iter().map(|e| e / s).collect()
}

fn weighted_reduce_branches(
    ctx: &ComputeContext,
    state: &ResidualStreamState,
    weights: &[f32],
) -> ComputeResult<DenseTensor> {
    let ResidualStreamState::MultiBranch {
        streams,
        batch,
        seq_len,
        num_branches,
        d_model,
    } = state
    else {
        return Err(ComputeError::InvalidArgument(
            "expected ResidualStreamState::MultiBranch",
        ));
    };
    let n_tok = batch * seq_len;
    let s_v = streams.to_f32_vec(ctx)?;
    let mut out_v = vec![0.0f32; n_tok * d_model];
    for t in 0..n_tok {
        for b in 0..*num_branches {
            let w = weights[b];
            let src = (t * num_branches + b) * d_model;
            let dst = t * d_model;
            for d in 0..*d_model {
                out_v[dst + d] += w * s_v[src + d];
            }
        }
    }
    DenseTensor::from_f32_slice(ctx, &[*batch as i64, *seq_len as i64, *d_model as i64], &out_v)
}

fn mix_multi_branch(
    ctx: &ComputeContext,
    state: &ResidualStreamState,
    sublayer_out: &DenseTensor,
    h_mat: &[f32],
    beta_post: &[f32],
) -> ComputeResult<ResidualStreamState> {
    let ResidualStreamState::MultiBranch {
        streams,
        batch,
        seq_len,
        num_branches,
        d_model,
    } = state
    else {
        return Err(ComputeError::InvalidArgument(
            "expected ResidualStreamState::MultiBranch",
        ));
    };
    let n_tok = batch * seq_len;
    let sub_2d = sublayer_out.reshape(&[n_tok as i64, *d_model as i64])?;
    let h_t = DenseTensor::from_f32_slice(ctx, &[*num_branches as i64, *num_branches as i64], h_mat)?;
    let beta_t = DenseTensor::from_f32_slice(ctx, &[*num_branches as i64], beta_post)?;
    let out_streams = mhc_branch_mix_fwd(ctx, streams, &sub_2d, &h_t, &beta_t)?;
    Ok(ResidualStreamState::MultiBranch {
        streams: out_streams,
        batch: *batch,
        seq_len: *seq_len,
        num_branches: *num_branches,
        d_model: *d_model,
    })
}
