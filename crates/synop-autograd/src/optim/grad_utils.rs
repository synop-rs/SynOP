use synop_compute::{
    ComputeContext, ComputeError, ComputeResult, DenseTensor, MutKey, TensorMutAssign,
    l2_norm_sq_f32, scale_inplace_f32, unscale_and_check_finite,
};
use synop_dtype::{FiniteF32, NonFiniteError, PositiveF32};

use super::Optimizer;

/// Compile-time-enforced affine token proving that every gradient tensor in the slice passed
/// a single fused finite-value check (no `NaN`, no `±Inf`) and that the context's
/// [`synop_compute::DeviceNumericStatus`] latch was clean.
///
/// Private fields prevent forging a `VerifiedGrads` without going through [`Self::verify`],
/// [`Self::clip_and_verify`], or [`GradScaler::try_unscale_and_verify`]. Because the token holds
/// a shared borrow `&'a [DenseTensor]`, Rust's borrow checker also prevents mutating the
/// gradients while the token is live.
/// Emits a concise `stderr` warning on non-finite fault when `SYNOP_WARN_NON_FINITE=1`.
fn warn_env_enabled() -> bool {
    match std::env::var("SYNOP_WARN_NON_FINITE") {
        Ok(v) => matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "1" | "true" | "yes" | "on"
        ),
        Err(_) => false,
    }
}

fn maybe_warn_non_finite(op: &str, index: usize, kind: &str) {
    if warn_env_enabled() {
        use std::io::Write;
        let mut err = std::io::stderr().lock();
        let _ = writeln!(
            err,
            "[SYNOP CRITICAL] op={op} index={index}: non-finite gradient ({kind}); optimizer step blocked"
        );
        let _ = err.flush();
    }
}

fn maybe_warn_grad_scaler_skip(prev_scale: f32, next_scale: f32, skipped_steps: usize) {
    if warn_env_enabled() {
        use std::io::Write;
        let mut err = std::io::stderr().lock();
        let _ = writeln!(
            err,
            "[SYNOP WARN] GradScaler: overflow/non-finite gradients detected; skipped_steps={skipped_steps}, scale {prev_scale:.3e} -> {next_scale:.3e}"
        );
        let _ = err.flush();
    }
}

pub struct VerifiedGrads<'a> {
    grads: &'a [DenseTensor],
    total_norm: FiniteF32,
}

impl core::fmt::Debug for VerifiedGrads<'_> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("VerifiedGrads")
            .field("len", &self.grads.len())
            .field("total_norm", &self.total_norm)
            .finish()
    }
}

impl<'a> VerifiedGrads<'a> {
    /// Fused single-pass finite validation + global L2 norm computation (zero extra memory pass).
    /// Also checks and clears `ctx.numeric_status()`.
    pub fn verify(ctx: &ComputeContext, grads: &'a [DenseTensor]) -> ComputeResult<Self> {
        ctx.numeric_status().check_and_clear()?;
        let total_norm = Self::fused_norm_and_finite_pass(ctx, grads)?;
        Ok(Self { grads, total_norm })
    }

    /// Zero-extra-pass fused global L2 norm + finite validation + optional in-place clipping.
    ///
    /// Reads every gradient element once to compute both global L2 norm and finiteness;
    /// rejects any `NaN`/`±Inf` (or latched `DeviceNumericStatus` fault) BEFORE clipping or
    /// issuing the token. On success, downgrades `&'a mut [DenseTensor]` to an immutable
    /// `VerifiedGrads<'a>` token ready for [`Optimizer::step_verified`].
    pub fn clip_and_verify(
        ctx: &ComputeContext,
        grads: &'a mut [DenseTensor],
        max_norm: PositiveF32,
    ) -> ComputeResult<Self> {
        ctx.numeric_status().check_and_clear()?;
        let raw_norm = Self::fused_norm_and_finite_pass(ctx, grads)?;
        let final_norm = if raw_norm.get() > max_norm.get() {
            // Both `max_norm` (> 0) and `raw_norm` (> max_norm > 0) are guaranteed finite positive.
            let clip_coef = max_norm.get() / raw_norm.get();
            for g in grads.iter_mut() {
                scale_inplace_f32(ctx, g, clip_coef)?;
            }
            max_norm.as_finite()
        } else {
            raw_norm
        };
        Ok(Self {
            grads: &*grads,
            total_norm: final_norm,
        })
    }

    fn fused_norm_and_finite_pass(
        ctx: &ComputeContext,
        grads: &[DenseTensor],
    ) -> ComputeResult<FiniteF32> {
        let mut total_sq = 0.0f64;
        for (tensor_idx, g) in grads.iter().enumerate() {
            if let Ok(slice) = g.as_host_f32() {
                // Single pass over host F32 memory: checks finiteness AND accumulates sum of squares.
                let mut acc = 0.0f64;
                for (elem_idx, &v) in slice.iter().enumerate() {
                    if let Some(kind) = NonFiniteError::classify_f32(v) {
                        ctx.numeric_status().record(tensor_idx as u32, kind);
                        maybe_warn_non_finite("VerifiedGrads::verify", elem_idx, kind.as_str());
                        return Err(ComputeError::NonFinite {
                            op: "VerifiedGrads::verify",
                            index: elem_idx,
                            kind,
                        });
                    }
                    let vf = v as f64;
                    acc += vf * vf;
                }
                total_sq += acc;
            } else {
                // Non-host device path (e.g., CUDA): compute device-side L2 norm squared,
                // which propagates NaN/Inf if any element is non-finite.
                let sq = l2_norm_sq_f32(ctx, g)?;
                if let Some(kind) = NonFiniteError::classify_f64(sq) {
                    ctx.numeric_status().record(tensor_idx as u32, kind);
                    maybe_warn_non_finite("VerifiedGrads::verify", tensor_idx, kind.as_str());
                    return Err(ComputeError::NonFinite {
                        op: "VerifiedGrads::verify",
                        index: tensor_idx,
                        kind,
                    });
                }
                total_sq += sq;
            }
        }
        FiniteF32::try_new(total_sq.sqrt() as f32).map_err(|kind| {
            ctx.numeric_status().record(0, kind);
            ComputeError::NonFinite {
                op: "VerifiedGrads::total_norm",
                index: 0,
                kind,
            }
        })
    }

    #[inline]
    pub fn as_slice(&self) -> &[DenseTensor] {
        self.grads
    }

    #[inline]
    pub const fn total_norm(&self) -> FiniteF32 {
        self.total_norm
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.grads.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.grads.is_empty()
    }
}

// ============================================================================
// FP16 Dynamic Loss Scaler (`torch.amp.GradScaler`)
// ============================================================================

/// Dynamic AMP Loss Scaler with device-side Inf/NaN detection & automatic backoff/growth.
#[derive(Clone, Debug)]
pub struct GradScaler {
    pub scale: f32,
    pub growth_factor: f32,
    pub backoff_factor: f32,
    pub growth_interval: usize,
    pub growth_tracker: usize,
    pub skipped_steps: usize,
}

impl Default for GradScaler {
    fn default() -> Self {
        Self::new(65536.0, 2.0, 0.5, 2000)
    }
}

impl GradScaler {
    pub fn new(init_scale: f32, growth_factor: f32, backoff_factor: f32, growth_interval: usize) -> Self {
        Self {
            scale: init_scale,
            growth_factor,
            backoff_factor,
            growth_interval: growth_interval.max(1),
            growth_tracker: 0,
            skipped_steps: 0,
        }
    }

    pub fn scale_grads_inplace(&self, ctx: &ComputeContext, grads: &mut [DenseTensor]) -> ComputeResult<()> {
        for g in grads.iter_mut() {
            scale_inplace_f32(ctx, g, self.scale)?;
        }
        Ok(())
    }

    /// Unscales `grads` by `1/scale` on device, checks for any Inf/NaN, and ONLY invokes
    /// `opt.step()` when all gradients are finite. Returns `true` if step was applied, `false` if skipped.
    pub fn step_and_update<O: Optimizer>(
        &mut self,
        ctx: &ComputeContext,
        opt: &mut O,
        params: &mut [&mut DenseTensor],
        grads: &mut [DenseTensor],
    ) -> ComputeResult<bool> {
        if self.scale <= 0.0 || !self.scale.is_finite() {
            return Err(ComputeError::InvalidArgument("GradScaler scale must be positive finite"));
        }
        let inv_scale = 1.0f32 / self.scale;
        let mut all_finite = true;
        for g in grads.iter_mut() {
            if !unscale_and_check_finite(ctx, g, inv_scale)? {
                all_finite = false;
            }
        }
        if all_finite {
            let grefs: Vec<&DenseTensor> = grads.iter().collect();
            opt.step(params, &grefs)?;
            self.growth_tracker += 1;
            if self.growth_tracker >= self.growth_interval {
                self.scale *= self.growth_factor;
                self.growth_tracker = 0;
            }
            Ok(true)
        } else {
            self.scale = (self.scale * self.backoff_factor).max(1.0);
            self.growth_tracker = 0;
            self.skipped_steps += 1;
            Ok(false)
        }
    }

    /// Transactional AMP unscale + verify: unscales `grads` by `1 / scale`, checks both device
    /// finiteness and `ctx.numeric_status()`, and returns `Ok(Some(VerifiedGrads))` ONLY when
    /// every gradient is finite.
    ///
    /// On overflow/NaN, backs off `scale`, clears `ctx.numeric_status()`, increments
    /// `skipped_steps`, and returns `Ok(None)` so the caller never even borrows `&mut params`.
    pub fn try_unscale_and_verify<'a>(
        &mut self,
        ctx: &ComputeContext,
        grads: &'a mut [DenseTensor],
    ) -> ComputeResult<Option<VerifiedGrads<'a>>> {
        let scale_pos = PositiveF32::try_new(self.scale).map_err(|_| {
            ComputeError::InvalidArgument("GradScaler scale must be positive finite")
        })?;
        let inv_scale = 1.0f32 / scale_pos.get();
        let mut all_finite = ctx.numeric_status().is_clean();
        for g in grads.iter_mut() {
            if !unscale_and_check_finite(ctx, g, inv_scale)? {
                all_finite = false;
            }
        }
        if !all_finite {
            ctx.numeric_status().clear();
            let prev_scale = self.scale;
            self.scale = (self.scale * self.backoff_factor).max(1.0);
            self.growth_tracker = 0;
            self.skipped_steps += 1;
            maybe_warn_grad_scaler_skip(prev_scale, self.scale, self.skipped_steps);
            return Ok(None);
        }
        let verified = match VerifiedGrads::verify(ctx, grads) {
            Ok(v) => v,
            Err(ComputeError::NonFinite { .. }) => {
                ctx.numeric_status().clear();
                let prev_scale = self.scale;
                self.scale = (self.scale * self.backoff_factor).max(1.0);
                self.growth_tracker = 0;
                self.skipped_steps += 1;
                maybe_warn_grad_scaler_skip(prev_scale, self.scale, self.skipped_steps);
                return Ok(None);
            }
            Err(e) => return Err(e),
        };
        self.growth_tracker += 1;
        if self.growth_tracker >= self.growth_interval {
            self.scale *= self.growth_factor;
            self.growth_tracker = 0;
        }
        Ok(Some(verified))
    }
}

// ============================================================================
// Global Grad Clipping & Micro-Batch GradAccumulator
// ============================================================================

pub fn clip_grad_norm_(
    ctx: &ComputeContext,
    grads: &mut [DenseTensor],
    max_norm: f32,
) -> ComputeResult<f32> {
    let mut total_sq = 0.0f64;
    for g in grads.iter() {
        total_sq += l2_norm_sq_f32(ctx, g)?;
    }
    let total_norm = total_sq.sqrt() as f32;
    if total_norm.is_finite() && total_norm > max_norm && max_norm > 0.0 {
        let clip_coef = max_norm / (total_norm + 1e-6);
        for g in grads.iter_mut() {
            scale_inplace_f32(ctx, g, clip_coef)?;
        }
    }
    Ok(total_norm)
}

pub struct GradAccumulator {
    accum: Vec<DenseTensor>,
    count: usize,
}

impl GradAccumulator {
    pub fn new() -> Self {
        Self { accum: Vec::new(), count: 0 }
    }
    pub const fn micro_steps(&self) -> usize { self.count }
    pub fn add_micro_grads(
        &mut self,
        ctx: &ComputeContext,
        micro_grads: Vec<DenseTensor>,
    ) -> ComputeResult<()> {
        if self.accum.is_empty() {
            self.accum = micro_grads;
        } else {
            if self.accum.len() != micro_grads.len() {
                return Err(ComputeError::InvalidArgument(
                    "GradAccumulator::add_micro_grads: micro_grads length mismatch",
                ));
            }
            MutKey::enter_region(|key| -> ComputeResult<()> {
                for (acc, g) in self.accum.iter_mut().zip(micro_grads.iter()) {
                    let taken = core::mem::replace(
                        acc,
                        DenseTensor::zeros(ctx, &[1], acc.dtype())?,
                    );
                    let (updated, ()) = taken
                        .into_access()
                        .in_mut_scope(key, |m| m.add_assign(ctx, g))
                        .map_err(|_| {
                            ComputeError::InvalidArgument(
                                "GradAccumulator::add_micro_grads: immutable accumulator tensor",
                            )
                        })?;
                    *acc = updated.into_inner();
                }
                Ok(())
            })?;
        }
        self.count += 1;
        Ok(())
    }
    pub fn finish_mean(&mut self, ctx: &ComputeContext) -> ComputeResult<Vec<DenseTensor>> {
        let mut out = core::mem::take(&mut self.accum);
        let c = self.count;
        self.count = 0;
        if c > 1 {
            let inv = 1.0f64 / (c as f64);
            MutKey::enter_region(|key| -> ComputeResult<()> {
                for g in &mut out {
                    let taken = core::mem::replace(
                        g,
                        DenseTensor::zeros(ctx, &[1], g.dtype())?,
                    );
                    let (updated, ()) = taken
                        .into_access()
                        .in_mut_scope(key, |m| m.mul_scalar_assign(ctx, inv))
                        .map_err(|_| {
                            ComputeError::InvalidArgument(
                                "GradAccumulator::finish_mean: immutable accumulator tensor",
                            )
                        })?;
                    *g = updated.into_inner();
                }
                Ok(())
            })?;
        }
        Ok(out)
    }
}

impl Default for GradAccumulator {
    fn default() -> Self { Self::new() }
}

#[cfg(test)]
mod step2_safety_tests {
    use super::*;
    use std::sync::Arc;
    use super::super::{AdamW, AdamWConfig};
    use synop_compute::DeviceNumericStatus;

    #[test]
    fn device_numeric_status_latches_first_op_tag_and_clears() {
        let st = DeviceNumericStatus::new();
        assert!(st.is_clean());
        assert!(st.check_and_clear().is_ok());

        st.record(42, NonFiniteError::PosInfinity);
        st.record(99, NonFiniteError::Nan);
        let snap = st.snapshot();
        assert!(!snap.is_clean());
        assert!(snap.has_pos_inf);
        assert!(snap.has_nan);
        assert_eq!(snap.first_op_tag, 42);
        assert_eq!(snap.primary_error(), Some(NonFiniteError::Nan));

        let err = st.check_and_clear().unwrap_err();
        match err {
            ComputeError::NonFinite { index, kind, .. } => {
                assert_eq!(index, 42);
                assert_eq!(kind, NonFiniteError::Nan);
            }
            other => panic!("unexpected error: {other:?}"),
        }
        assert!(st.is_clean());
    }

    #[test]
    fn verified_grads_clips_and_blocks_nan_before_mutating_weights() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut w = DenseTensor::from_f32_slice(&ctx, &[4], &[1.0, 2.0, 3.0, 4.0]).unwrap();
        let mut opt = AdamW::new(
            Arc::clone(&ctx),
            &[&w],
            AdamWConfig {
                lr: 0.1,
                ..AdamWConfig::default()
            },
        )
        .unwrap();

        // 1. Clean gradient with L2 norm = 10.0 clipped to max_norm = 1.0 in a single fused pass
        let mut grads = vec![DenseTensor::from_f32_slice(&ctx, &[4], &[6.0, 8.0, 0.0, 0.0]).unwrap()];
        let max_norm = PositiveF32::try_new(1.0).unwrap();
        let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, max_norm).unwrap();
        assert!((verified.total_norm().get() - 1.0).abs() < 1e-5);
        opt.step_verified(&mut [&mut w], verified).unwrap();
        let after_clean = w.to_f32_vec(&ctx).unwrap();
        assert!((after_clean[0] - 1.0).abs() > 1e-3);

        // 2. NaN gradient rejected BEFORE touching weights
        let mut bad_grads =
            vec![DenseTensor::from_f32_slice(&ctx, &[4], &[0.1, f32::NAN, 0.2, 0.3]).unwrap()];
        let err = VerifiedGrads::clip_and_verify(&ctx, &mut bad_grads, max_norm).unwrap_err();
        assert!(matches!(err, ComputeError::NonFinite { index: 1, kind: NonFiniteError::Nan, .. }));
        // Weights must remain bit-identical to before the bad step!
        assert_eq!(w.to_f32_vec(&ctx).unwrap(), after_clean);
        // NumericStatus latch was also armed and clears cleanly
        assert!(!ctx.numeric_status().is_clean());
        ctx.numeric_status().clear();

        // 3. Latched DeviceNumericStatus aborts step even if grad slice looks finite
        ctx.numeric_status().record(7, NonFiniteError::PosInfinity);
        let mut ok_grads = vec![DenseTensor::from_f32_slice(&ctx, &[4], &[0.1, 0.1, 0.1, 0.1]).unwrap()];
        let err2 = VerifiedGrads::clip_and_verify(&ctx, &mut ok_grads, max_norm).unwrap_err();
        assert!(matches!(err2, ComputeError::NonFinite { index: 7, kind: NonFiniteError::PosInfinity, .. }));
        assert_eq!(w.to_f32_vec(&ctx).unwrap(), after_clean);
    }

    #[test]
    fn grad_scaler_try_unscale_and_verify_skips_without_touching_params() {
        let ctx = ComputeContext::cpu(2).unwrap();
        let mut scaler = GradScaler::new(1024.0, 2.0, 0.5, 2);
        let mut inf_grads =
            vec![DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, f32::INFINITY]).unwrap()];
        let res = scaler.try_unscale_and_verify(&ctx, &mut inf_grads).unwrap();
        assert!(res.is_none());
        assert_eq!(scaler.skipped_steps, 1);
        assert!((scaler.scale - 512.0).abs() < 1e-4);
        assert!(ctx.numeric_status().is_clean());

        let mut clean_grads = vec![DenseTensor::from_f32_slice(&ctx, &[2], &[512.0, -512.0]).unwrap()];
        let verified = scaler
            .try_unscale_and_verify(&ctx, &mut clean_grads)
            .unwrap()
            .expect("clean unscaled grads must issue VerifiedGrads token");
        assert!((verified.total_norm().get() - core::f32::consts::SQRT_2).abs() < 1e-4);
    }
}
