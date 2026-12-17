//! Zero-cost (`0`-byte `PhantomData`) numeric typestate for tensors:
//! - [`Finite`]: proven free of `NaN`, `+Inf`, and `-Inf` (weights, activations, losses, RL).
//! - [`MaskSafe`]: proven free of `NaN` and `+Inf`; `-Inf` permitted solely for attention masks
//!   and masked logits.
//! - [`Unverified`]: unvalidated external / FFI / disk ingress; cannot enter finite-only
//!   operations until promoted via [`TypedTensor::verify_finite`] or [`TypedTensor::verify_mask_safe`].
//!
//! `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()` is enforced at compile time.

#![forbid(unsafe_code)]

use core::marker::PhantomData;

use synop_dtype::NonFiniteError;

use crate::kernels::tensor_core_cpu::BinaryBroadcastOp;
use crate::ops::softmax;
use crate::optim_ops::log_softmax;
use crate::tensor::{ComputeContext, ComputeError, ComputeResult, DenseTensor};
use crate::tensor_core_ops::binary_broadcast;

mod sealed {
    pub trait Sealed {}
}

/// Sealed compile-time marker describing the proven IEEE-754 numeric domain of a [`TypedTensor`].
pub trait NumericState: sealed::Sealed + Copy + 'static {
    const NAME: &'static str;
}

/// Proven free of `NaN`, `+Inf`, and `-Inf`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Finite;
impl sealed::Sealed for Finite {}
impl NumericState for Finite {
    const NAME: &'static str = "Finite";
}

/// Proven free of `NaN` and `+Inf`; `-Inf` is permitted for causal/padding attention masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct MaskSafe;
impl sealed::Sealed for MaskSafe {}
impl NumericState for MaskSafe {
    const NAME: &'static str = "MaskSafe";
}

/// Unvalidated external / FFI / checkpoint ingress. Must be promoted before finite-only use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Unverified;
impl sealed::Sealed for Unverified {}
impl NumericState for Unverified {
    const NAME: &'static str = "Unverified";
}

/// Zero-overhead typestate wrapper around [`DenseTensor`] carrying compile-time numeric provenance.
#[repr(transparent)]
#[derive(Clone)]
pub struct TypedTensor<M: NumericState = Finite> {
    inner: DenseTensor,
    _marker: PhantomData<M>,
}

// Compile-time proof that PhantomData typestate adds exactly 0 bytes.
const _: () = {
    assert!(core::mem::size_of::<TypedTensor<Finite>>() == core::mem::size_of::<DenseTensor>());
    assert!(core::mem::size_of::<TypedTensor<MaskSafe>>() == core::mem::size_of::<DenseTensor>());
    assert!(core::mem::size_of::<TypedTensor<Unverified>>() == core::mem::size_of::<DenseTensor>());
};

impl<M: NumericState> TypedTensor<M> {
    #[inline]
    pub const fn state_name() -> &'static str {
        M::NAME
    }

    #[inline]
    pub fn as_dense(&self) -> &DenseTensor {
        &self.inner
    }

    #[inline]
    pub fn into_dense(self) -> DenseTensor {
        self.inner
    }

    #[inline]
    pub fn shape(&self) -> Vec<usize> {
        self.inner.dims()[..self.inner.rank()].to_vec()
    }

    #[inline]
    pub fn numel(&self) -> usize {
        self.inner.numel()
    }
}

/// Validates that a host-accessible tensor has no `NaN` and no `+Inf` (`-Inf` is permitted).
fn validate_mask_safe_dense(
    ctx: &ComputeContext,
    t: &DenseTensor,
    op: &'static str,
) -> ComputeResult<()> {
    if let Ok(slice) = t.as_host_f32() {
        for (idx, &v) in slice.iter().enumerate() {
            if v.is_nan() {
                ctx.numeric_status().record(0, NonFiniteError::Nan);
                return Err(ComputeError::NonFinite {
                    op,
                    index: idx,
                    kind: NonFiniteError::Nan,
                });
            }
            if v.is_infinite() && v.is_sign_positive() {
                ctx.numeric_status().record(0, NonFiniteError::PosInfinity);
                return Err(ComputeError::NonFinite {
                    op,
                    index: idx,
                    kind: NonFiniteError::PosInfinity,
                });
            }
        }
    }
    Ok(())
}

/// Validates that a host-accessible tensor is strictly finite (`!NaN && !+Inf && !-Inf`).
fn validate_finite_dense(
    ctx: &ComputeContext,
    t: &DenseTensor,
    op: &'static str,
) -> ComputeResult<()> {
    if let Err(err) = t.assert_finite(op) {
        if let ComputeError::NonFinite { kind, .. } = err {
            ctx.numeric_status().record(0, kind);
        }
        return Err(err);
    }
    Ok(())
}

impl TypedTensor<Unverified> {
    /// Wraps an unvalidated [`DenseTensor`] (e.g., from FFI, disk, or external caller).
    #[inline]
    pub fn from_raw(inner: DenseTensor) -> Self {
        Self {
            inner,
            _marker: PhantomData,
        }
    }

    /// Promotes an `Unverified` tensor to [`Finite`], rejecting any `NaN`, `+Inf`, or `-Inf`.
    pub fn verify_finite(
        self,
        ctx: &ComputeContext,
        op: &'static str,
    ) -> ComputeResult<TypedTensor<Finite>> {
        validate_finite_dense(ctx, &self.inner, op)?;
        Ok(TypedTensor {
            inner: self.inner,
            _marker: PhantomData,
        })
    }

    /// Promotes an `Unverified` tensor to [`MaskSafe`], rejecting `NaN` and `+Inf` while
    /// permitting `-Inf` attention masks.
    pub fn verify_mask_safe(
        self,
        ctx: &ComputeContext,
        op: &'static str,
    ) -> ComputeResult<TypedTensor<MaskSafe>> {
        validate_mask_safe_dense(ctx, &self.inner, op)?;
        Ok(TypedTensor {
            inner: self.inner,
            _marker: PhantomData,
        })
    }
}

impl TypedTensor<Finite> {
    /// Creates a proven-`Finite` FP32 tensor, rejecting any `NaN` or `±Inf` at construction.
    pub fn from_f32_slice(
        ctx: &ComputeContext,
        dims: &[i64],
        data: &[f32],
    ) -> ComputeResult<Self> {
        let inner = DenseTensor::from_f32_slice_finite(ctx, dims, data)?;
        Ok(Self {
            inner,
            _marker: PhantomData,
        })
    }

    /// Creates a zero-initialized proven-`Finite` FP32 tensor.
    pub fn zeros_f32(ctx: &ComputeContext, dims: &[i64]) -> ComputeResult<Self> {
        let inner = DenseTensor::zeros_f32(ctx, dims)?;
        Ok(Self {
            inner,
            _marker: PhantomData,
        })
    }

    /// Zero-cost widening: every `Finite` tensor is trivially `MaskSafe` (`Finite ⊂ MaskSafe`).
    #[inline]
    pub fn into_mask_safe(self) -> TypedTensor<MaskSafe> {
        TypedTensor {
            inner: self.inner,
            _marker: PhantomData,
        }
    }
}

impl TypedTensor<MaskSafe> {
    /// Creates a proven-`MaskSafe` FP32 tensor (rejects `NaN` and `+Inf`, permits `-Inf`).
    pub fn from_f32_slice(
        ctx: &ComputeContext,
        dims: &[i64],
        data: &[f32],
    ) -> ComputeResult<Self> {
        for (idx, &v) in data.iter().enumerate() {
            if v.is_nan() {
                ctx.numeric_status().record(0, NonFiniteError::Nan);
                return Err(ComputeError::NonFinite {
                    op: "TypedTensor<MaskSafe>::from_f32_slice",
                    index: idx,
                    kind: NonFiniteError::Nan,
                });
            }
            if v.is_infinite() && v.is_sign_positive() {
                ctx.numeric_status().record(0, NonFiniteError::PosInfinity);
                return Err(ComputeError::NonFinite {
                    op: "TypedTensor<MaskSafe>::from_f32_slice",
                    index: idx,
                    kind: NonFiniteError::PosInfinity,
                });
            }
        }
        let inner = DenseTensor::from_f32_slice(ctx, dims, data)?;
        Ok(Self {
            inner,
            _marker: PhantomData,
        })
    }

    /// Constructs a causal upper-triangular attention mask `[seq_len, seq_len]` with `0.0` on/below
    /// the diagonal and `-Inf` strictly above the diagonal.
    pub fn causal_mask_f32(ctx: &ComputeContext, seq_len: usize) -> ComputeResult<Self> {
        if seq_len == 0 {
            return Err(ComputeError::InvalidArgument(
                "causal_mask_f32: seq_len must be > 0",
            ));
        }
        let mut data = vec![0.0f32; seq_len * seq_len];
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                data[i * seq_len + j] = f32::NEG_INFINITY;
            }
        }
        let inner = DenseTensor::from_f32_slice(ctx, &[seq_len as i64, seq_len as i64], &data)?;
        Ok(Self {
            inner,
            _marker: PhantomData,
        })
    }
}

/// Finite-preserving elementwise broadcast addition (`Finite + Finite -> Finite`), rejecting
/// overflow to `±Inf`.
pub fn add_finite(
    ctx: &ComputeContext,
    a: &TypedTensor<Finite>,
    b: &TypedTensor<Finite>,
) -> ComputeResult<TypedTensor<Finite>> {
    let out = binary_broadcast(ctx, a.as_dense(), b.as_dense(), BinaryBroadcastOp::Add)?;
    validate_finite_dense(ctx, &out, "add_finite")?;
    Ok(TypedTensor {
        inner: out,
        _marker: PhantomData,
    })
}

/// Applies an additive attention mask (`Finite + MaskSafe -> MaskSafe`), proving no `NaN`/`+Inf`.
pub fn apply_additive_mask(
    ctx: &ComputeContext,
    scores: &TypedTensor<Finite>,
    mask: &TypedTensor<MaskSafe>,
) -> ComputeResult<TypedTensor<MaskSafe>> {
    let out = binary_broadcast(ctx, scores.as_dense(), mask.as_dense(), BinaryBroadcastOp::Add)?;
    validate_mask_safe_dense(ctx, &out, "apply_additive_mask")?;
    Ok(TypedTensor {
        inner: out,
        _marker: PhantomData,
    })
}

/// Purifying softmax (`MaskSafe -> Finite`): consumes masked logits (including `-Inf` and
/// fully-masked `-Inf` rows) and produces a proven `Finite` probability distribution.
pub fn softmax_mask_safe(
    ctx: &ComputeContext,
    logits: &TypedTensor<MaskSafe>,
) -> ComputeResult<TypedTensor<Finite>> {
    let out = softmax(ctx, logits.as_dense())?;
    validate_finite_dense(ctx, &out, "softmax_mask_safe")?;
    Ok(TypedTensor {
        inner: out,
        _marker: PhantomData,
    })
}

/// Mask-preserving log-softmax (`MaskSafe -> MaskSafe`): consumes masked logits (where masked
/// entries are `-Inf`, yielding `-Inf` log-probabilities) while rejecting any `NaN` (e.g., an
/// all-`-Inf` row) or `+Inf`.
pub fn log_softmax_mask_safe(
    ctx: &ComputeContext,
    logits: &TypedTensor<MaskSafe>,
) -> ComputeResult<TypedTensor<MaskSafe>> {
    let out = log_softmax(ctx, logits.as_dense())?;
    validate_mask_safe_dense(ctx, &out, "log_softmax_mask_safe")?;
    Ok(TypedTensor {
        inner: out,
        _marker: PhantomData,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn typestate_zero_overhead_and_state_transitions() {
        let ctx = ComputeContext::cpu(2).unwrap();

        // 1. NaN rejected by BOTH verify_finite and verify_mask_safe
        let nan_raw = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, f32::NAN]).unwrap();
        assert!(TypedTensor::<Unverified>::from_raw(nan_raw.clone())
            .verify_finite(&ctx, "test")
            .is_err());
        assert!(TypedTensor::<Unverified>::from_raw(nan_raw)
            .verify_mask_safe(&ctx, "test")
            .is_err());
        ctx.numeric_status().clear();

        // 2. +Inf rejected by BOTH verify_finite and verify_mask_safe
        let pos_inf = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, f32::INFINITY]).unwrap();
        assert!(TypedTensor::<Unverified>::from_raw(pos_inf.clone())
            .verify_finite(&ctx, "test")
            .is_err());
        assert!(TypedTensor::<Unverified>::from_raw(pos_inf)
            .verify_mask_safe(&ctx, "test")
            .is_err());
        ctx.numeric_status().clear();

        // 3. -Inf rejected by verify_finite, ACCEPTED by verify_mask_safe!
        let neg_inf = DenseTensor::from_f32_slice(&ctx, &[2], &[1.0, f32::NEG_INFINITY]).unwrap();
        assert!(TypedTensor::<Unverified>::from_raw(neg_inf.clone())
            .verify_finite(&ctx, "test")
            .is_err());
        ctx.numeric_status().clear();
        let mask_safe = TypedTensor::<Unverified>::from_raw(neg_inf)
            .verify_mask_safe(&ctx, "test")
            .expect("-Inf must be accepted as MaskSafe");

        // 4. softmax_mask_safe purifies MaskSafe -> Finite (including fully -Inf rows!)
        let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &mask_safe).unwrap();
        let pv = probs.as_dense().to_f32_vec(&ctx).unwrap();
        assert!((pv[0] - 1.0).abs() < 1e-6 && pv[1].abs() < 1e-6);

        let all_masked = TypedTensor::<MaskSafe>::from_f32_slice(
            &ctx,
            &[2, 2],
            &[f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0, 0.0],
        )
        .unwrap();
        let safe_probs = softmax_mask_safe(&ctx, &all_masked).unwrap();
        let sv = safe_probs.as_dense().to_f32_vec(&ctx).unwrap();
        assert!(sv.iter().all(|v| v.is_finite()));
        assert_eq!(sv[0], 0.0);
        assert_eq!(sv[1], 0.0);
        assert!((sv[2] - 0.5).abs() < 1e-5);
        assert!((sv[3] - 0.5).abs() < 1e-5);

        // 5. Causal mask pipeline: Finite scores + MaskSafe causal mask -> MaskSafe -> Finite probs
        let scores = TypedTensor::<Finite>::from_f32_slice(
            &ctx,
            &[3, 3],
            &[1.0, 2.0, 3.0, 1.0, 1.0, 9.0, 0.0, 0.0, 0.0],
        )
        .unwrap();
        let cmask = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, 3).unwrap();
        let masked = apply_additive_mask(&ctx, &scores, &cmask).unwrap();
        let attn = softmax_mask_safe(&ctx, &masked).unwrap();
        let av = attn.as_dense().to_f32_vec(&ctx).unwrap();
        assert!((av[0] - 1.0).abs() < 1e-5 && av[1] == 0.0 && av[2] == 0.0);
        assert!((av[3] - 0.5).abs() < 1e-5 && (av[4] - 0.5).abs() < 1e-5 && av[5] == 0.0);
        assert!((av[6] - 1.0 / 3.0).abs() < 1e-5);

        // 6. Finite overflow to +Inf is caught by add_finite
        let huge = TypedTensor::<Finite>::from_f32_slice(&ctx, &[1], &[f32::MAX]).unwrap();
        assert!(add_finite(&ctx, &huge, &huge).is_err());
    }
}
