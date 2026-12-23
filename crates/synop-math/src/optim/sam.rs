//! Sharpness-Aware Minimization (`Sam` / Adaptive `ASAM`, Foret et al. ICLR 2021 / Kwon et al. ICML 2021).
//!
//! Composes cleanly with **ANY** SynOP [`Optimizer`] (`AdamW`, `Sgd`, `Lion`, `Muon`, etc.) or
//! [`crate::AsyncGradOffloader`] via an explicit two-step protocol:
//! 1. `first_step(&mut self, params, grads)`: computes perturbation `ε(w) = ρ · g / (‖g‖₂ + eps)`
//!    (or Adaptive SAM `ε(w) = ρ · (w² ⊙ g) / (‖|w| ⊙ g‖₂ + eps)`), saves `ε(w)`, and moves `w ← w + ε(w)`.
//! 2. Caller runs a 2nd forward/backward pass at `w + ε(w)` to obtain `g_adv = ∇L(w + ε(w))`.
//! 3. `second_step(&mut self, params, adv_grads, base_opt)`: restores `w ← w - ε(w)` and applies
//!    `base_opt.step(params, adv_grads)` (with NumericFirewall NaN/Inf protection).

use std::sync::Arc;

use synop_compute::{
    add, axpy_f32, l2_norm_sq, mul, scale_f32, ComputeContext, ComputeError, ComputeResult,
    DenseTensor,
};

use super::{validate_finite_grads, Optimizer};

/// Hyperparameters for [`Sam`] (Sharpness-Aware Minimization) / Adaptive SAM (`adaptive = true`).
#[derive(Clone, Copy, Debug)]
pub struct SamConfig {
    /// Perturbation neighborhood radius `ρ > 0` (typically `0.05` for SAM, `0.5–2.0` for ASAM).
    pub rho: f32,
    /// When `true`, enables Adaptive SAM (ASAM, scale-invariant weight-proportional perturbation).
    pub adaptive: bool,
    /// Numerical stability denominator epsilon.
    pub eps: f32,
}

impl Default for SamConfig {
    fn default() -> Self {
        Self {
            rho: 0.05,
            adaptive: false,
            eps: 1e-12,
        }
    }
}

/// Composable Sharpness-Aware Minimization (`SAM` / `ASAM`) wrapper operating directly on
/// device-resident CPU or CUDA `DenseTensor`s (`#![forbid(unsafe_code)]`).
pub struct Sam {
    ctx: Arc<ComputeContext>,
    cfg: SamConfig,
    saved_eps: Vec<Option<DenseTensor>>,
}

impl Sam {
    pub fn new(ctx: Arc<ComputeContext>, num_params: usize, cfg: SamConfig) -> ComputeResult<Self> {
        if !cfg.rho.is_finite() || cfg.rho < 0.0 {
            return Err(ComputeError::InvalidArgument(
                "SamConfig::rho must be finite and >= 0",
            ));
        }
        if !cfg.eps.is_finite() || cfg.eps <= 0.0 {
            return Err(ComputeError::InvalidArgument(
                "SamConfig::eps must be finite and > 0",
            ));
        }
        Ok(Self {
            ctx,
            cfg,
            saved_eps: vec![None; num_params],
        })
    }

    pub const fn config(&self) -> SamConfig {
        self.cfg
    }

    pub fn is_perturbed(&self) -> bool {
        self.saved_eps.iter().any(|e| e.is_some())
    }

    /// Step 1 of SAM/ASAM: computes adversarial perturbation `ε(w)` from `grads`, saves it, and
    /// moves `params` to `w + ε(w)`. Returns the global gradient norm used for scaling.
    pub fn first_step(
        &mut self,
        params: &mut [&mut DenseTensor],
        grads: &[&DenseTensor],
    ) -> ComputeResult<f64> {
        if params.len() != grads.len() || params.len() != self.saved_eps.len() {
            return Err(ComputeError::InvalidArgument(
                "Sam::first_step: parameter/gradient count mismatch",
            ));
        }
        validate_finite_grads(grads)?;

        // 1. Compute global L2 norm: ‖g‖₂ (SAM) or ‖|w| ⊙ g‖₂ (ASAM) on-device.
        let mut total_sq = 0.0f64;
        for (p, g) in params.iter().zip(grads.iter()) {
            let term_sq = if self.cfg.adaptive {
                let wg = mul(&self.ctx, p, g)?;
                l2_norm_sq(&self.ctx, &wg)?
            } else {
                l2_norm_sq(&self.ctx, g)?
            };
            if !term_sq.is_finite() {
                return Err(ComputeError::InvalidArgument(
                    "Sam::first_step: non-finite gradient norm rejected",
                ));
            }
            total_sq += term_sq;
        }
        let grad_norm = total_sq.sqrt();
        let scale = (self.cfg.rho as f64 / (grad_norm + self.cfg.eps as f64)) as f32;

        // 2. Compute and apply perturbation w <- w + ε(w)
        for (idx, (p, g)) in params.iter_mut().zip(grads.iter()).enumerate() {
            let eps_w = if self.cfg.adaptive {
                let w2 = mul(&self.ctx, p, p)?;
                let w2g = mul(&self.ctx, &w2, g)?;
                scale_f32(&self.ctx, &w2g, scale)?
            } else {
                scale_f32(&self.ctx, g, scale)?
            };
            let perturbed = add(&self.ctx, p, &eps_w)?;
            **p = perturbed;
            self.saved_eps[idx] = Some(eps_w);
        }

        Ok(grad_norm)
    }

    /// Restores `params` from `w + ε(w)` back to `w` without applying a base optimizer step.
    /// Useful when combining SAM with custom schedulers, gradient clipping, or `AsyncGradOffloader`.
    pub fn restore(&mut self, params: &mut [&mut DenseTensor]) -> ComputeResult<()> {
        if params.len() != self.saved_eps.len() {
            return Err(ComputeError::InvalidArgument(
                "Sam::restore: parameter count mismatch",
            ));
        }
        for (idx, p) in params.iter_mut().enumerate() {
            if let Some(eps_w) = self.saved_eps[idx].take() {
                let restored = axpy_f32(&self.ctx, p, &eps_w, -1.0)?;
                **p = restored;
            }
        }
        Ok(())
    }

    /// Step 2 of SAM/ASAM: validates `adv_grads`, restores `w ← w - ε(w)`, and delegates the
    /// actual parameter update to ANY base [`Optimizer`] (`AdamW`, `Sgd`, `Lion`, `Muon`, etc.).
    pub fn second_step<O: Optimizer>(
        &mut self,
        params: &mut [&mut DenseTensor],
        adv_grads: &[&DenseTensor],
        base_optimizer: &mut O,
    ) -> ComputeResult<()> {
        if params.len() != adv_grads.len() || params.len() != self.saved_eps.len() {
            return Err(ComputeError::InvalidArgument(
                "Sam::second_step: parameter/gradient count mismatch",
            ));
        }
        // Always restore weights even if `adv_grads` contains NaN/Inf so model weights stay clean!
        self.restore(params)?;
        validate_finite_grads(adv_grads)?;
        // Device-resident finiteness check (works on CUDA GPU as well as CPU).
        for g in adv_grads {
            let n2 = l2_norm_sq(&self.ctx, g)?;
            if !n2.is_finite() {
                return Err(ComputeError::InvalidArgument(
                    "Sam::second_step: non-finite (NaN/Inf) adversarial gradient rejected",
                ));
            }
        }
        base_optimizer.step(params, adv_grads)
    }
}
