use core::ptr::NonNull;
use synop_nn::{
    AelifNeuron, AelifSpikingBlock, AlifNeuron, BitPackedSpikeLinear, EpropLinear,
    IzhikevichNeuron, LifNeuron, PlifNeuron, SpikformerBlock, SpikformerConfig, SplitMix64,
    StdpSynapse,
};
use crate::{SynopTensorHandle, cpu_ctx};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, map_compute_err, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::handles::{
    SynopNnAelifBlockHandle, SynopNnAelifHandle, SynopNnAlifHandle,
    SynopNnBitPackedLinearHandle, SynopNnEpropLinearHandle, SynopNnIzhikevichHandle,
    SynopNnLifHandle, SynopNnPlifHandle, SynopNnSpikformerHandle, SynopNnStdpSynapseHandle,
};
use super::types::{
    SynopNnBitPackedStats, decode_aelif_preset, decode_reset_mode, decode_surrogate,
    write_optional_tensor, write_slice_out,
};

// ============================================================================
// 9. Neuromorphic SNN (LIF, PLIF, ALIF, AELIF, Izhikevich, Spikformer, BitPacked, e-prop, STDP)
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_nn_lif_new(
    beta: f32,
    threshold: f32,
    surrogate_alpha: f32,
    out_handle: *mut *mut SynopNnLifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopNnLifHandle::into_raw(LifNeuron {
            beta,
            threshold,
            surrogate_alpha,
        });
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_lif_step(
    handle: *const SynopNnLifHandle,
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn) = h
            .inner
            .step_infer(&ctx, hx.as_dense(), hv.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_plif_new(
    num_neurons: usize,
    init_beta: f32,
    threshold: f32,
    surrogate_tag: u32,
    surrogate_alpha: f32,
    reset_mode_tag: u32,
    out_handle: *mut *mut SynopNnPlifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let p = PlifNeuron::new(
            &ctx,
            num_neurons,
            init_beta,
            threshold,
            decode_surrogate(surrogate_tag)?,
            surrogate_alpha,
            decode_reset_mode(reset_mode_tag)?,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnPlifHandle::into_raw(p);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_plif_step(
    handle: *const SynopNnPlifHandle,
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn, vp) = h
            .inner
            .step(&ctx, hx.as_dense(), hv.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        write_optional_tensor(out_v_pre, vp);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_plif_effective_betas(
    handle: *const SynopNnPlifHandle,
    out_betas: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let betas = h.inner.effective_betas(&ctx).map_err(map_compute_err)?;
        write_slice_out(&betas, out_betas, cap, out_len, "out_betas")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_alif_new(
    beta_mem: f32,
    rho_adapt: f32,
    base_threshold: f32,
    beta_adapt: f32,
    reset_mode_tag: u32,
    out_handle: *mut *mut SynopNnAlifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let n = AlifNeuron::new(
            beta_mem,
            rho_adapt,
            base_threshold,
            beta_adapt,
            decode_reset_mode(reset_mode_tag)?,
        );
        *out_slot = SynopNnAlifHandle::into_raw(n);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_alif_step(
    handle: *const SynopNnAlifHandle,
    x: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    a_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_a_next: *mut *mut SynopTensorHandle,
    out_thresh: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(x, "x")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let ha = require_non_null(a_prev, "a_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn, an, th) = h
            .inner
            .step(&ctx, hx.as_dense(), hv.as_dense(), ha.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        write_optional_tensor(out_a_next, an);
        write_optional_tensor(out_thresh, th);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aelif_new(
    num_neurons: usize,
    preset_tag: u32,
    surrogate_tag: u32,
    surrogate_alpha: f32,
    out_handle: *mut *mut SynopNnAelifHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let n = AelifNeuron::new(
            &ctx,
            num_neurons,
            decode_aelif_preset(preset_tag)?,
            decode_surrogate(surrogate_tag)?,
            surrogate_alpha,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnAelifHandle::into_raw(n);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_aelif_step(
    handle: *const SynopNnAelifHandle,
    current: *const SynopTensorHandle,
    v_prev: *const SynopTensorHandle,
    w_prev: *const SynopTensorHandle,
    out_spikes: *mut *mut SynopTensorHandle,
    out_v_next: *mut *mut SynopTensorHandle,
    out_w_next: *mut *mut SynopTensorHandle,
    out_v_pre: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(current, "current")?;
        let hv = require_non_null(v_prev, "v_prev")?;
        let hw = require_non_null(w_prev, "w_prev")?;
        let out_sp = require_non_null_mut(out_spikes, "out_spikes")?;
        let ctx = cpu_ctx()?;
        let (sp, vn, wn, vp) = h
            .inner
            .step(&ctx, hc.as_dense(), hv.as_dense(), hw.as_dense())
            .map_err(map_compute_err)?;
        *out_sp = SynopTensorHandle::into_raw(sp);
        write_optional_tensor(out_v_next, vn);
        write_optional_tensor(out_w_next, wn);
        write_optional_tensor(out_v_pre, vp);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aelif_block_new(
    hidden_dim: usize,
    time_steps: usize,
    preset_tag: u32,
    seed: u64,
    out_handle: *mut *mut SynopNnAelifBlockHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let blk = AelifSpikingBlock::new(
            &ctx,
            hidden_dim,
            time_steps,
            decode_aelif_preset(preset_tag)?,
            &mut rng,
        )
        .map_err(map_compute_err)?;
        *out_slot = SynopNnAelifBlockHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_aelif_block_forward(
    handle: *const SynopNnAelifBlockHandle,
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
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_izhikevich_new(
    preset_tag: u32,
    out_handle: *mut *mut SynopNnIzhikevichHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let n = match preset_tag {
            0 => IzhikevichNeuron::regular_spiking(),
            1 => IzhikevichNeuron::fast_spiking(),
            2 => IzhikevichNeuron::chattering(),
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown Izhikevich preset tag {preset_tag}"),
                ))
            }
        };
        *out_slot = SynopNnIzhikevichHandle::into_raw(n);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_izhikevich_init_state(
    handle: *const SynopNnIzhikevichHandle,
    n: usize,
    out_v: *mut f32,
    out_u: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (v, u) = h.inner.init_state(n);
        write_slice_out(&v, out_v, n, core::ptr::null_mut(), "out_v")?;
        write_slice_out(&u, out_u, n, core::ptr::null_mut(), "out_u")
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_izhikevich_step(
    handle: *const SynopNnIzhikevichHandle,
    i_ext: *const f32,
    len: usize,
    v_inout: *mut f32,
    u_inout: *mut f32,
    out_spikes: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let i_s = require_slice(i_ext, len, "i_ext")?;
        let v_s = require_slice_mut(v_inout, len, "v_inout")?;
        let u_s = require_slice_mut(u_inout, len, "u_inout")?;
        let sp = h.inner.step(i_s, v_s, u_s).map_err(map_compute_err)?;
        write_slice_out(&sp, out_spikes, len, core::ptr::null_mut(), "out_spikes")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_spikformer_new(
    hidden_size: usize,
    num_heads: usize,
    ffn_hidden: usize,
    num_timesteps: usize,
    beta: f32,
    threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnSpikformerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = SpikformerConfig {
            hidden_size,
            num_heads,
            ffn_hidden,
            num_timesteps,
            beta,
            threshold,
        };
        let blk = SpikformerBlock::new(&ctx, cfg, &mut rng).map_err(map_compute_err)?;
        *out_slot = SynopNnSpikformerHandle::into_raw(blk);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_spikformer_forward(
    handle: *const SynopNnSpikformerHandle,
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
            .forward_infer(&ctx, hx.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_bitpacked_linear_new(
    in_features: usize,
    out_features: usize,
    bias: bool,
    seed: u64,
    out_handle: *mut *mut SynopNnBitPackedLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = BitPackedSpikeLinear::new(&ctx, in_features, out_features, bias, &mut rng)
            .map_err(map_compute_err)?;
        *out_slot = SynopNnBitPackedLinearHandle::into_raw(lin);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_bitpacked_linear_forward(
    handle: *const SynopNnBitPackedLinearHandle,
    spikes: *const SynopTensorHandle,
    out_y: *mut *mut SynopTensorHandle,
    out_stats: *mut SynopNnBitPackedStats,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hs = require_non_null(spikes, "spikes")?;
        let out_slot = require_non_null_mut(out_y, "out_y")?;
        let ctx = cpu_ctx()?;
        let (y, active, density) = h
            .inner
            .forward_events(&ctx, hs.as_dense())
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(y);
        if let Some(os) = NonNull::new(out_stats) {
            // SAFETY: `os` is non-null and writable.
            unsafe {
                *os.as_ptr() = SynopNnBitPackedStats {
                    density: density as f64,
                    active_events: active as u32,
                    _pad0: 0,
                };
            }
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_eprop_linear_new(
    in_features: usize,
    out_features: usize,
    beta_mem: f32,
    threshold: f32,
    seed: u64,
    out_handle: *mut *mut SynopNnEpropLinearHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut rng = SplitMix64::new(seed);
        let lin = EpropLinear::new(in_features, out_features, beta_mem, threshold, &mut rng);
        *out_slot = SynopNnEpropLinearHandle::into_raw(lin);
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_eprop_linear_step(
    handle: *mut SynopNnEpropLinearHandle,
    x_pre: *const f32,
    in_len: usize,
    learning_signal: *const f32,
    ls_len: usize,
    out_spikes: *mut f32,
    out_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let xp = require_slice(x_pre, in_len, "x_pre")?;
        let ls = if learning_signal.is_null() {
            None
        } else {
            Some(require_slice(learning_signal, ls_len, "learning_signal")?)
        };
        let sp = h
            .inner
            .step_and_accumulate(xp, ls)
            .map_err(map_compute_err)?;
        write_slice_out(&sp, out_spikes, out_cap, out_len, "out_spikes")
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_nn_stdp_synapse_new(
    in_features: usize,
    out_features: usize,
    init_weight: f32,
    decay_pre: f32,
    decay_post: f32,
    a_plus: f32,
    a_minus: f32,
    out_handle: *mut *mut SynopNnStdpSynapseHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let syn = StdpSynapse::new(
            in_features,
            out_features,
            init_weight,
            decay_pre,
            decay_post,
            a_plus,
            a_minus,
        );
        *out_slot = SynopNnStdpSynapseHandle::into_raw(syn);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_stdp_synapse_update(
    handle: *mut SynopNnStdpSynapseHandle,
    s_pre: *const f32,
    pre_len: usize,
    s_post: *const f32,
    post_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let sp = require_slice(s_pre, pre_len, "s_pre")?;
        let sq = require_slice(s_post, post_len, "s_post")?;
        h.inner.update(sp, sq).map_err(map_compute_err)
    })
}

#[no_mangle]
pub extern "C" fn synop_nn_stdp_synapse_copy_weight(
    handle: *const SynopNnStdpSynapseHandle,
    out_weight: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_slice_out(&h.inner.weight, out_weight, cap, out_len, "out_weight")
    })
}

