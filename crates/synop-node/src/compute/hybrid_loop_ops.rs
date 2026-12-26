//! Layer 1 (`synop-compute::hybrid_ops`) Householder Gated DeltaProduct (GDP) recurrence,
//! AdaLN-modulated RMSNorm, and Adaptive-Delta gated state update Node-API v9 bindings.

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::{adaln_rmsnorm, adaptive_delta_state_update, gated_deltaproduct_recurrence};

use crate::{compute_err, cpu_ctx, NativeTensor};

/// Exact Gated DeltaProduct recurrence (Householder-product linear RNN with `n_h >= 1`,
/// supporting prefill `S >= 1`, `O(1)` decode `S == 1`, GVA `H_v % H_k == 0`, and optional
/// negative-eigenvalue Householder reflections `allowNegEigval`).
///
/// Detaches a unique Copy-on-Write buffer from `state` so the input tensor is never mutated in
/// place, returning `{ out, state }`.
#[napi(js_name = "computeGatedDeltaProductRecurrence")]
#[allow(clippy::too_many_arguments)]
pub fn compute_gated_deltaproduct_recurrence(
    env: Env,
    q: &NativeTensor,
    k: &NativeTensor,
    v: &NativeTensor,
    a: &NativeTensor,
    b: &NativeTensor,
    a_log: &NativeTensor,
    dt_bias: &NativeTensor,
    state: &NativeTensor,
    allow_neg_eigval: Option<bool>,
) -> Result<Object> {
    let ctx = cpu_ctx()?;
    let mut next_state = state.tensor_ref()?.clone();
    next_state.ensure_unique_storage(&ctx).map_err(compute_err)?;
    let out = gated_deltaproduct_recurrence(
        &ctx,
        q.tensor_ref()?,
        k.tensor_ref()?,
        v.tensor_ref()?,
        a.tensor_ref()?,
        b.tensor_ref()?,
        a_log.tensor_ref()?,
        dt_bias.tensor_ref()?,
        allow_neg_eigval.unwrap_or(false),
        &mut next_state,
    )
    .map_err(compute_err)?;
    let mut obj = env.create_object()?;
    obj.set("out", NativeTensor::from_inner(out))?;
    obj.set("state", NativeTensor::from_inner(next_state))?;
    Ok(obj)
}

/// AdaLN-modulated RMSNorm:
/// `y = (x * rsqrt(mean(x^2, -1) + eps) * weight) * (1.0 + scale) + shift`.
#[napi(js_name = "computeAdalnRmsnorm")]
pub fn compute_adaln_rmsnorm(
    x: &NativeTensor,
    weight: &NativeTensor,
    scale: &NativeTensor,
    shift: &NativeTensor,
    eps: Option<f64>,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let eps_f64 = eps.unwrap_or(1e-6);
    if !eps_f64.is_finite() || eps_f64 < 0.0 || !(eps_f64 as f32).is_finite() {
        return Err(Error::new(
            Status::InvalidArg,
            "adalnRmsnorm requires finite non-negative eps",
        ));
    }
    let out = adaln_rmsnorm(
        &ctx,
        x.tensor_ref()?,
        weight.tensor_ref()?,
        scale.tensor_ref()?,
        shift.tensor_ref()?,
        eps_f64 as f32,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}

/// Adaptive-delta gated state update:
/// `out = state + sigmoid(gateLogits) * softplus(baseAlphaRaw) * (proposal - state)`.
#[napi(js_name = "computeAdaptiveDeltaStateUpdate")]
pub fn compute_adaptive_delta_state_update(
    state: &NativeTensor,
    proposal: &NativeTensor,
    gate_logits: &NativeTensor,
    base_alpha_raw: &NativeTensor,
) -> Result<NativeTensor> {
    let ctx = cpu_ctx()?;
    let out = adaptive_delta_state_update(
        &ctx,
        state.tensor_ref()?,
        proposal.tensor_ref()?,
        gate_logits.tensor_ref()?,
        base_alpha_raw.tensor_ref()?,
    )
    .map_err(compute_err)?;
    Ok(NativeTensor::from_inner(out))
}
