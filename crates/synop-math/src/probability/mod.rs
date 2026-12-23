//! Layer 3 Probability & Information Theory module (1st-class `MathBranch::Probability`).
//!
//! Organized by mathematical concept:
//! - [`distributions`]: Special functions (`ln_gamma`, `digamma`, `erf_f64`) and distributions
//!   (`Categorical`, `Normal`, `Dirichlet`) with exact `f64` densities, entropies, KL divergences, and Philox sampling
//! - [`information`]: `shannon_entropy`, `cross_entropy`, `kl_divergence`, `js_divergence`,
//!   exact `wasserstein_1d`, and `mutual_information_2d`
//! - [`ProbabilityEngine`]: Batch `DenseTensor` distribution & divergence engine (`tensor_entropy_from_logits`,
//!   `tensor_kl_from_logits`, `tensor_js_from_logits`) suitable for RL policy KL/entropy regularization.

pub mod distributions;
pub mod information;

pub use distributions::{Categorical, Dirichlet, Normal, digamma, erf_f64, ln_gamma};
pub use information::{
    cross_entropy, js_divergence, kl_divergence, mutual_information_2d, shannon_entropy,
    wasserstein_1d,
};

use synop_compute::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use synop_dtype::NonFiniteError;

use crate::math_domain::{f64_to_tensor, tensor_to_f64};

/// First-class engine for probability distributions, divergences, optimal-transport distances,
/// and batched `DenseTensor` logit entropy / KL / JS evaluation.
#[derive(Clone, Copy, Debug, Default)]
pub struct ProbabilityEngine;

impl ProbabilityEngine {
    pub const fn new() -> Self {
        Self
    }

    pub fn shannon_entropy(&self, p: &[f64]) -> ComputeResult<f64> {
        shannon_entropy(p)
    }

    pub fn cross_entropy(&self, p: &[f64], q: &[f64]) -> ComputeResult<f64> {
        cross_entropy(p, q)
    }

    pub fn kl_divergence(&self, p: &[f64], q: &[f64]) -> ComputeResult<f64> {
        kl_divergence(p, q)
    }

    pub fn js_divergence(&self, p: &[f64], q: &[f64]) -> ComputeResult<f64> {
        js_divergence(p, q)
    }

    pub fn wasserstein_1d(&self, u: &[f64], v: &[f64]) -> ComputeResult<f64> {
        wasserstein_1d(u, v)
    }

    pub fn mutual_information_2d(&self, joint: &[f64], rows: usize, cols: usize) -> ComputeResult<f64> {
        mutual_information_2d(joint, rows, cols)
    }

    /// Computes per-row Shannon entropy $H(\mathrm{softmax}(\text{logits}_b))$ for a 1D `[K]` or
    /// 2D `[B, K]` tensor, returning a `[B]` (or `[1]`) `DenseTensor` preserving the input dtype.
    pub fn tensor_entropy_from_logits(
        &self,
        ctx: &ComputeContext,
        logits: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let (batch, classes) = extract_batch_classes(logits)?;
        let vals = tensor_to_f64(ctx, logits)?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            let row = &vals[b * classes..(b + 1) * classes];
            let cat = Categorical::from_logits(row)?;
            out.push(cat.entropy()?);
        }
        f64_to_tensor(ctx, &[batch as i64], logits.dtype(), &out)
    }

    /// Computes per-row KL divergence $D_{\mathrm{KL}}(\mathrm{softmax}(p_b) \| \mathrm{softmax}(q_b))$
    /// for matching 1D `[K]` or 2D `[B, K]` logit tensors, returning a `[B]` `DenseTensor`.
    pub fn tensor_kl_from_logits(
        &self,
        ctx: &ComputeContext,
        p_logits: &DenseTensor,
        q_logits: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let (batch, classes) = extract_batch_classes(p_logits)?;
        let (q_batch, q_classes) = extract_batch_classes(q_logits)?;
        if batch != q_batch || classes != q_classes {
            return Err(ComputeError::InvalidArgument(
                "ProbabilityEngine::tensor_kl_from_logits: shape mismatch",
            ));
        }
        let p_vals = tensor_to_f64(ctx, p_logits)?;
        let q_vals = tensor_to_f64(ctx, q_logits)?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            let cp = Categorical::from_logits(&p_vals[b * classes..(b + 1) * classes])?;
            let cq = Categorical::from_logits(&q_vals[b * classes..(b + 1) * classes])?;
            out.push(cp.kl_to(&cq)?);
        }
        f64_to_tensor(ctx, &[batch as i64], p_logits.dtype(), &out)
    }

    /// Computes per-row symmetric Jensen-Shannon divergence for matching 1D `[K]` or 2D `[B, K]`
    /// logit tensors, returning a `[B]` `DenseTensor`.
    pub fn tensor_js_from_logits(
        &self,
        ctx: &ComputeContext,
        p_logits: &DenseTensor,
        q_logits: &DenseTensor,
    ) -> ComputeResult<DenseTensor> {
        let (batch, classes) = extract_batch_classes(p_logits)?;
        let (q_batch, q_classes) = extract_batch_classes(q_logits)?;
        if batch != q_batch || classes != q_classes {
            return Err(ComputeError::InvalidArgument(
                "ProbabilityEngine::tensor_js_from_logits: shape mismatch",
            ));
        }
        let p_vals = tensor_to_f64(ctx, p_logits)?;
        let q_vals = tensor_to_f64(ctx, q_logits)?;
        let mut out = Vec::with_capacity(batch);
        for b in 0..batch {
            let cp = Categorical::from_logits(&p_vals[b * classes..(b + 1) * classes])?;
            let cq = Categorical::from_logits(&q_vals[b * classes..(b + 1) * classes])?;
            out.push(js_divergence(cp.probs(), cq.probs())?);
        }
        f64_to_tensor(ctx, &[batch as i64], p_logits.dtype(), &out)
    }
}

fn extract_batch_classes(t: &DenseTensor) -> ComputeResult<(usize, usize)> {
    let dims = t.dims();
    match t.rank() {
        1 if dims[0] > 0 => Ok((1, dims[0])),
        2 if dims[0] > 0 && dims[1] > 0 => Ok((dims[0], dims[1])),
        _ => Err(ComputeError::InvalidArgument(
            "ProbabilityEngine: expected non-empty 1D [K] or 2D [B, K] logits tensor",
        )),
    }
}

pub(crate) fn check_finite_f64(v: f64, op: &'static str, index: usize) -> ComputeResult<f64> {
    if let Some(kind) = NonFiniteError::classify_f64(v) {
        return Err(ComputeError::NonFinite { op, index, kind });
    }
    Ok(v)
}

pub(crate) fn check_finite_slice_f64(xs: &[f64], op: &'static str) -> ComputeResult<()> {
    for (i, &v) in xs.iter().enumerate() {
        check_finite_f64(v, op, i)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probability_engine_batched_tensor_entropy_kl_and_js() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let eng = ProbabilityEngine::new();

        // Row 0: uniform [0, 0, 0, 0] => H = ln(4)
        // Row 1: peaked [20, 0, 0, 0] => H ≈ 0
        let p_logits = DenseTensor::from_slice::<f64>(
            &ctx,
            &[2, 4],
            &[0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let h = eng.tensor_entropy_from_logits(&ctx, &p_logits).unwrap();
        let h_vals = h.to_vec::<f64>(&ctx).unwrap();
        assert!((h_vals[0] - 4.0_f64.ln()).abs() < 1e-12);
        assert!(h_vals[1] < 1e-6);

        let kl_self = eng
            .tensor_kl_from_logits(&ctx, &p_logits, &p_logits)
            .unwrap()
            .to_vec::<f64>(&ctx)
            .unwrap();
        assert!(kl_self[0].abs() < 1e-12 && kl_self[1].abs() < 1e-12);

        let q_logits = DenseTensor::from_slice::<f64>(
            &ctx,
            &[2, 4],
            &[1.0, 0.0, 0.0, 0.0, 0.0, 20.0, 0.0, 0.0],
        )
        .unwrap();
        let js1 = eng
            .tensor_js_from_logits(&ctx, &p_logits, &q_logits)
            .unwrap()
            .to_vec::<f64>(&ctx)
            .unwrap();
        let js2 = eng
            .tensor_js_from_logits(&ctx, &q_logits, &p_logits)
            .unwrap()
            .to_vec::<f64>(&ctx)
            .unwrap();
        assert!((js1[0] - js2[0]).abs() < 1e-12);
        assert!((js1[1] - 2.0_f64.ln()).abs() < 1e-5);
    }
}
