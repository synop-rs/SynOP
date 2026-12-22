use core::ptr::NonNull;
use synop_autograd::Tape;
use synop_nn::{
    AffinityKind, AuxLossFreeBiasState, LatentBottleneckProjector, MoeBalancePolicy,
    MoeDispatchPolicy, MoeLayer, MoeRoutingPlan, MoeRoutingTelemetry, MoeTokenProjector,
    RoutingSelection, SharedExpertBranch, SplitMix64, SwiGluExpert, UniversalMoeBlock,
    UniversalMoeConfig, UniversalMoeRouter,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice,
};

use super::handles::{
    SynopNnAuxBiasHandle, SynopNnLatentProjectorHandle, SynopNnMoeLayerHandle,
    SynopNnMoeRouterHandle, SynopNnSharedExpertHandle, SynopNnSwiGluExpertHandle,
    SynopNnUniversalMoeHandle,
};
use super::types::{SynopNnMoeTelemetry, write_optional_tensor, write_slice_out};

// ============================================================================
// 4. Universal MoE, Router, Experts, Latent Projector & Aux-Loss-Free Bias
// ============================================================================

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_universal_moe_new(
    d_model: usize,
    num_routed_experts: usize,
    top_k: usize,
    d_ffn_routed: usize,
    num_shared_experts: usize,
    d_ffn_shared: usize,
    latent_dim: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnUniversalMoeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let cfg = UniversalMoeConfig {
            d_model,
            latent_dim: if latent_dim == 0 {
                None
            } else {
                Some(latent_dim)
            },
            use_latent_norm: latent_dim > 0,
            num_routed_experts,
            top_k,
            d_ffn_routed,
            num_shared_experts,
            d_ffn_shared: if d_ffn_shared == 0 {
                d_ffn_routed
            } else {
                d_ffn_shared
            },
            gated_shared_expert: false,
            affinity: AffinityKind::Softmax,
            selection: RoutingSelection::StandardTopK,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            bias_update_gamma: 0.001,
            balance_policy: MoeBalancePolicy::default(),
            dispatch_policy: MoeDispatchPolicy::Dropless,
        };
        let blk = UniversalMoeBlock::new(&ctx, cfg, seed).map_err(map_compute_err)?;
        *out_slot = SynopNnUniversalMoeHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_universal_moe_forward(
    handle: *const SynopNnUniversalMoeHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_telemetry: *mut SynopNnMoeTelemetry,
    out_expert_loads: *mut u32,
    loads_cap: usize,
    out_loads_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, tel) = h
            .inner
            .forward_moe(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        if let Some(ot) = NonNull::new(out_telemetry) {
            // SAFETY: `ot` is non-null and writable.
            unsafe {
                *ot.as_ptr() = SynopNnMoeTelemetry {
                    total_balance_loss: tel.total_balance_loss as f64,
                    load_cv: tel.load_cv as f64,
                    num_tokens: hx.as_dense().dims()[0] as u32,
                    top_k: h.inner.router.top_k as u32,
                    total_routed_assignments: tel.total_routed_assignments as u32,
                    dropped_assignments: tel.dropped_assignments as u32,
                };
            }
        }
        if !out_expert_loads.is_null() || !out_loads_len.is_null() {
            let loads_u32: Vec<u32> = tel.expert_loads.iter().map(|&v| v as u32).collect();
            write_slice_out(
                &loads_u32,
                out_expert_loads,
                loads_cap,
                out_loads_len,
                "out_expert_loads",
            )?;
        }
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_moe_router_new(
    d_model: usize,
    num_experts: usize,
    top_k: usize,
    affinity_tag: u32,
    norm_topk_prob: bool,
    routed_scaling_factor: f32,
    bias_gamma: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnMoeRouterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let aff = match affinity_tag {
            0 => AffinityKind::Softmax,
            1 => AffinityKind::Sigmoid,
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown AffinityKind tag {affinity_tag}"),
                ))
            }
        };
        let ctx = cpu_ctx()?;
        let router = UniversalMoeRouter::new(
            &ctx,
            d_model,
            num_experts,
            top_k,
            aff,
            RoutingSelection::StandardTopK,
            norm_topk_prob,
            routed_scaling_factor,
            MoeBalancePolicy::default(),
            MoeDispatchPolicy::Dropless,
            bias_gamma,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnMoeRouterHandle::into_raw(router);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_moe_router_route(
    handle: *const SynopNnMoeRouterHandle,
    x: *const SynopTensorHandle,
    batch_size: usize,
    out_telemetry: *mut SynopNnMoeTelemetry,
    out_expert_loads: *mut u32,
    loads_cap: usize,
    out_loads_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_tel = require_non_null_mut(out_telemetry, "out_telemetry")?;
        let ctx = cpu_ctx()?;
        let xt = hx.as_dense();
        let bs = batch_size.max(1);
        let n_tok = xt.dims()[0];
        let seq_len = (n_tok / bs).max(1);
        let plan: MoeRoutingPlan = h
            .inner
            .route(&ctx, xt, bs, seq_len)
            .map_err(map_compute_err)?;
        let telem: &MoeRoutingTelemetry = &plan.telemetry;
        *out_tel = SynopNnMoeTelemetry {
            total_balance_loss: telem.total_balance_loss as f64,
            load_cv: telem.load_cv as f64,
            num_tokens: plan.per_token_routes.len() as u32,
            top_k: h.inner.top_k as u32,
            total_routed_assignments: telem.total_routed_assignments as u32,
            dropped_assignments: telem.dropped_assignments as u32,
        };
        if !out_expert_loads.is_null() || !out_loads_len.is_null() {
            let loads_u32: Vec<u32> = telem.expert_loads.iter().map(|&v| v as u32).collect();
            write_slice_out(
                &loads_u32,
                out_expert_loads,
                loads_cap,
                out_loads_len,
                "out_expert_loads",
            )?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_moe_layer_new(
    d_model: usize,
    d_ff: usize,
    num_experts: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnMoeLayerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let layer =
            MoeLayer::new(&ctx, d_model, d_ff, num_experts, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnMoeLayerHandle::into_raw(layer);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_moe_layer_forward(
    handle: *const SynopNnMoeLayerHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_probs: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let mut tape = Tape::new(ctx);
        let x_leaf = tape.leaf(hx.as_dense().clone(), false);
        let mut leaves = Vec::new();
        let (y, probs) = h
            .inner
            .forward_train(&mut tape, &x_leaf, &mut leaves)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y.data().clone());
        write_optional_tensor(out_probs, probs.data().clone());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aux_bias_new(
    num_experts: usize,
    update_rate_gamma: f32,
    bias_clamp: f32,
    has_bias_clamp: bool,
    out_handle: *mut *mut SynopNnAuxBiasHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let clamp = if has_bias_clamp {
            Some(bias_clamp)
        } else {
            None
        };
        *out_slot = SynopNnAuxBiasHandle::into_raw(AuxLossFreeBiasState::new(
            num_experts,
            update_rate_gamma,
            clamp,
        ));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aux_bias_update(
    handle: *mut SynopNnAuxBiasHandle,
    expert_loads: *const u32,
    len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let loads = require_slice(expert_loads, len, "expert_loads")?;
        let loads_usize: Vec<usize> = loads.iter().map(|&v| v as usize).collect();
        h.inner.update_from_loads(&loads_usize);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aux_bias_copy(
    handle: *const SynopNnAuxBiasHandle,
    out_biases: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_slice_out(&h.inner.expert_bias, out_biases, cap, out_len, "out_biases")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_new(
    d_model: usize,
    d_latent: usize,
    use_latent_norm: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnLatentProjectorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let proj = LatentBottleneckProjector::new(&ctx, d_model, d_latent, use_latent_norm, seed)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnLatentProjectorHandle::into_raw(proj);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_ratio(
    handle: *const SynopNnLatentProjectorHandle,
    out_ratio: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ratio, "out_ratio")?;
        *out = h.inner.compression_ratio();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_compress(
    handle: *const SynopNnLatentProjectorHandle,
    x: *const SynopTensorHandle,
    out_z: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_z, "out_z")?;
        let ctx = cpu_ctx()?;
        let z = h
            .inner
            .compress(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(z);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_latent_projector_expand(
    handle: *const SynopNnLatentProjectorHandle,
    z: *const SynopTensorHandle,
    out_x: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hz = require_non_null(z, "z")?;
        let out_slot = require_non_null_mut(out_x, "out_x")?;
        let ctx = cpu_ctx()?;
        let x = h
            .inner
            .expand(&ctx, hz.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(x);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_swiglu_expert_new(
    d_io: usize,
    d_ffn: usize,
    seed: u64,
    out_handle: *mut *mut SynopNnSwiGluExpertHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let exp = SwiGluExpert::new(&ctx, d_io, d_ffn, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnSwiGluExpertHandle::into_raw(exp);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_swiglu_expert_forward(
    handle: *const SynopNnSwiGluExpertHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_shared_expert_new(
    num_shared: usize,
    d_model: usize,
    d_ffn_shared: usize,
    with_sigmoid_gate: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnSharedExpertHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let br = SharedExpertBranch::new(
            &ctx,
            num_shared,
            d_model,
            d_ffn_shared,
            with_sigmoid_gate,
            seed,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnSharedExpertHandle::into_raw(br);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_shared_expert_forward(
    handle: *const SynopNnSharedExpertHandle,
    x: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let y = h
            .inner
            .forward(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

