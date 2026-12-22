use core::ffi::c_char;
use core::ptr::NonNull;

use synop_dtype::ScalarDType;
use synop_model::{
    CalibrationStatsSlot, ControlWindowSlot, DenoisingTrajectorySlot, DiscreteDiffusionStateSlot,
    KvCachePrecisionSpec, ModelStateSlot, ModelStateSlotKind, ParamPathId, PrecisionScope,
    QatStePolicy, SpikingStateSlot, StateForkPolicy, StateSlotId, StateSlotKey, SurrogateKind,
    WorldLatentSlot,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice,
};
use crate::foundation::parse_dtype;

use super::types::{
    QUANT_RECIPE_PRESET_NAMES, SynopModelKvCachePrecisionInfo, SynopModelPrecisionManagerHandle,
    SynopModelPrecisionPathInfo, SynopModelPrecisionScopeInfo, SynopModelQatStePolicyInfo,
    SynopModelStateContainerHandle, SynopModelStateStampInfo, copy_str_buf, map_model_err,
    optional_cstr, parse_descale_granularity, parse_net_role, parse_scaling_type, require_cstr,
    write_cstr_buf,
};

// ============================================================================
// 3. Precision SSOT (PrecisionMapManager, PrecisionScope, QatStePolicy, KvCachePrecisionSpec)
// ============================================================================

/// Frees a `SynopModelPrecisionManagerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_precision_manager_free(
    handle: *mut SynopModelPrecisionManagerHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_precision_manager`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the monotonic guard epoch of a `PrecisionMapManager`.
#[no_mangle]
pub extern "C" fn synop_model_precision_manager_guard_epoch(
    handle: *const SynopModelPrecisionManagerHandle,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        *out = h.inner.guard_epoch();
        Ok(())
    })
}

/// Resolves the 4-domain precision entry for `path_index` and optional `role_cstr` (NULL = `"backbone"`).
#[no_mangle]
pub extern "C" fn synop_model_precision_manager_resolve_path(
    handle: *const SynopModelPrecisionManagerHandle,
    path_index: u32,
    role_cstr: *const c_char,
    out_info: *mut SynopModelPrecisionPathInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let role_name = optional_cstr(role_cstr, "role_cstr")?.unwrap_or("backbone");
        let out = require_non_null_mut(out_info, "out_info")?;
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid path_index".to_string()))?;
        let role = parse_net_role(role_name)?;
        let e = h.inner.resolve_4domain(role, pid).map_err(map_model_err)?;
        *out = SynopModelPrecisionPathInfo {
            weight_format: copy_str_buf::<48>(&format!("{:?}", e.weight_format)),
            forward_dtype: copy_str_buf::<24>(e.activation_scope.forward_dtype.canonical_name()),
            accum_dtype: copy_str_buf::<24>(e.activation_scope.accum_dtype.canonical_name()),
            fp32_coord_pinned: u8::from(e.fp32_coord_pinned),
            _pad0: [0u8; 7],
        };
        Ok(())
    })
}

/// Builds a `PrecisionScope` from Layer 0 dtype policy for `forward_dtype_cstr`.
#[no_mangle]
pub extern "C" fn synop_model_precision_scope_from_dtype(
    forward_dtype_cstr: *const c_char,
    out_info: *mut SynopModelPrecisionScopeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let dt_name = require_cstr(forward_dtype_cstr, "forward_dtype_cstr")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let dt = parse_dtype(dt_name)?;
        let sc = PrecisionScope::from_layer0_policy(dt);
        *out = SynopModelPrecisionScopeInfo {
            forward_dtype: copy_str_buf::<24>(sc.forward_dtype.canonical_name()),
            backward_dtype: copy_str_buf::<24>(sc.backward_dtype.canonical_name()),
            accum_dtype: copy_str_buf::<24>(sc.accum_dtype.canonical_name()),
            norm_accum_dtype: copy_str_buf::<24>(sc.norm_accum_dtype.canonical_name()),
            softmax_accum_dtype: copy_str_buf::<24>(sc.softmax_accum_dtype.canonical_name()),
            residual_dtype: copy_str_buf::<24>(sc.residual_dtype.canonical_name()),
            allow_tf32: u8::from(sc.allow_tf32),
            allow_fp8_gemm: u8::from(sc.allow_fp8_gemm),
            _pad0: [0u8; 6],
        };
        Ok(())
    })
}

/// Queries the number of built-in `QuantRecipePreset` variants (14).
#[no_mangle]
pub extern "C" fn synop_model_quant_recipe_preset_count(out_count: *mut usize) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = QUANT_RECIPE_PRESET_NAMES.len();
        Ok(())
    })
}

/// Writes the canonical `QuantRecipePreset` name at `index` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_quant_recipe_preset_at(
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let name = QUANT_RECIPE_PRESET_NAMES.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "quant preset index {index} out of range (len={})",
                    QUANT_RECIPE_PRESET_NAMES.len()
                ),
            )
        })?;
        write_cstr_buf(name, out_buf, cap, out_len)
    })
}

/// Constructs a `QatStePolicy` and writes its POD snapshot into `out_info`.
#[no_mangle]
pub extern "C" fn synop_model_qat_ste_policy_init(
    dual_axis: bool,
    stochastic_bwd_rounding: bool,
    clamp_grad_outside_range: bool,
    out_info: *mut SynopModelQatStePolicyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_info, "out_info")?;
        let policy = QatStePolicy {
            surrogate: SurrogateKind::StraightThrough,
            mode: if dual_axis {
                QatStePolicy::MODE_DUAL_AXIS_STE
            } else {
                QatStePolicy::MODE_WEIGHT_ONLY_STE
            },
            stochastic_bwd_rounding,
            clamp_grad_outside_range,
            _pad: 0,
        };
        *out = SynopModelQatStePolicyInfo {
            surrogate_kind: policy.surrogate as u32,
            mode: policy.mode,
            is_dual_axis: u8::from(policy.mode == QatStePolicy::MODE_DUAL_AXIS_STE),
            stochastic_bwd_rounding: u8::from(policy.stochastic_bwd_rounding),
            clamp_grad_outside_range: u8::from(policy.clamp_grad_outside_range),
        };
        Ok(())
    })
}

/// Constructs and validates a `KvCachePrecisionSpec` and populates `out_info`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_kv_cache_precision_spec_validate(
    k_dtype_cstr: *const c_char,
    v_dtype_cstr: *const c_char,
    scale_dtype_cstr: *const c_char,
    descale_granularity_cstr: *const c_char,
    k_scaling_cstr: *const c_char,
    v_scaling_cstr: *const c_char,
    allow_fp8_qk_gemm: bool,
    force_fp32_softmax_lse: bool,
    quant_group_size: u16,
    out_info: *mut SynopModelKvCachePrecisionInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let k_dt = parse_dtype(require_cstr(k_dtype_cstr, "k_dtype_cstr")?)?;
        let v_dt = parse_dtype(require_cstr(v_dtype_cstr, "v_dtype_cstr")?)?;
        let s_dt = match optional_cstr(scale_dtype_cstr, "scale_dtype_cstr")? {
            Some(s) => parse_dtype(s)?,
            None => ScalarDType::F32,
        };
        let dg = parse_descale_granularity(
            optional_cstr(descale_granularity_cstr, "descale_granularity_cstr")?
                .unwrap_or("per_head"),
        )?;
        let ks = parse_scaling_type(
            optional_cstr(k_scaling_cstr, "k_scaling_cstr")?.unwrap_or("per_channel"),
        )?;
        let vs = parse_scaling_type(
            optional_cstr(v_scaling_cstr, "v_scaling_cstr")?.unwrap_or("per_channel"),
        )?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let spec = KvCachePrecisionSpec {
            k_dtype: k_dt,
            v_dtype: v_dt,
            scale_dtype: s_dt,
            descale_granularity: dg,
            k_scaling: ks,
            v_scaling: vs,
            allow_fp8_qk_gemm,
            force_fp32_softmax_lse,
            quant_group_size: if quant_group_size == 0 {
                128
            } else {
                quant_group_size
            },
            _pad: [0; 2],
        };
        spec.validate().map_err(map_model_err)?;
        *out = SynopModelKvCachePrecisionInfo {
            k_dtype: copy_str_buf::<24>(&format!("{:?}", spec.k_dtype)),
            v_dtype: copy_str_buf::<24>(&format!("{:?}", spec.v_dtype)),
            scale_dtype: copy_str_buf::<24>(&format!("{:?}", spec.scale_dtype)),
            quant_group_size: u32::from(spec.quant_group_size),
            descale_granularity: spec.descale_granularity as u8,
            k_scaling: spec.k_scaling as u8,
            v_scaling: spec.v_scaling as u8,
            allow_fp8_qk_gemm: u8::from(spec.allow_fp8_qk_gemm),
            force_fp32_softmax_lse: u8::from(spec.force_fp32_softmax_lse),
            is_valid: 1,
            _pad0: [0u8; 2],
        };
        Ok(())
    })
}

// ============================================================================
// 4. CoW ModelStateContainer (`StateBank`)
// ============================================================================

/// Frees a `SynopModelStateContainerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_state_container_free(handle: *mut SynopModelStateContainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_state_container` or `fork_branch`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Reads epoch, generation, and slot count from a `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_stamp(
    handle: *const SynopModelStateContainerHandle,
    out_stamp: *mut SynopModelStateStampInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_stamp, "out_stamp")?;
        let stamp = h.inner.stamp();
        *out = SynopModelStateStampInfo {
            epoch: stamp.epoch,
            generation: stamp.generation,
            slot_count: h.inner.len() as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Advances the state container epoch with CAS check against `expected_epoch`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_advance_epoch(
    handle: *mut SynopModelStateContainerHandle,
    expected_epoch: u64,
    out_next_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_next_epoch, "out_next_epoch")?;
        *out = h
            .inner
            .advance_epoch(expected_epoch)
            .map_err(map_model_err)?;
        Ok(())
    })
}

/// Inserts a `SpikingStateSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_spiking(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    membrane_potential: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let mp = require_non_null(membrane_potential, "membrane_potential")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let slot = SpikingStateSlot::new(mp.as_dense().clone(), None).map_err(map_model_err)?;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::Spiking),
                ModelStateSlot::Spiking(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `WorldLatentSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_world_latent(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    latent_z: *const SynopTensorHandle,
    world_step: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let lz = require_non_null(latent_z, "latent_z")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let slot = WorldLatentSlot::new(lz.as_dense().clone(), None, None, world_step);
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::WorldLatent),
                ModelStateSlot::WorldLatent(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `ControlWindowSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_control_window(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    obs_window: *const SynopTensorHandle,
    action_chunk: *const SynopTensorHandle,
    control_hz: u32,
    tick: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let obs = require_non_null(obs_window, "obs_window")?;
        let act = require_non_null(action_chunk, "action_chunk")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let hz = if control_hz == 0 { 50 } else { control_hz };
        let slot = ControlWindowSlot::new(
            obs.as_dense().clone(),
            act.as_dense().clone(),
            None,
            hz,
            tick,
        )
        .map_err(map_model_err)?;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::ControlWindow),
                ModelStateSlot::ControlWindow(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `DenoisingTrajectorySlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_denoising_trajectory(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    noisy_latent: *const SynopTensorHandle,
    total_steps: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let nl = require_non_null(noisy_latent, "noisy_latent")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let steps = if total_steps == 0 { 10 } else { total_steps };
        let slot =
            DenoisingTrajectorySlot::new(nl.as_dense().clone(), steps).map_err(map_model_err)?;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::DenoisingTrajectory),
                ModelStateSlot::DenoisingTrajectory(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `DiscreteDiffusionStateSlot` into the `ModelStateContainer` and writes remaining masks.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_state_container_insert_discrete_diffusion(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    prompt_tokens: *const u32,
    prompt_len: usize,
    gen_len: usize,
    mask_token_id: u32,
    total_steps: u32,
    out_remaining_masks: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let prompt = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let out_rem = require_non_null_mut(out_remaining_masks, "out_remaining_masks")?;
        let ctx = cpu_ctx()?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let g_len = if gen_len == 0 { 8 } else { gen_len };
        let steps = if total_steps == 0 { 4 } else { total_steps };
        let slot = DiscreteDiffusionStateSlot::new(
            prompt,
            g_len,
            mask_token_id,
            steps,
            ctx.device().handle(),
        )
        .map_err(map_model_err)?;
        *out_rem = slot.remaining_masks() as u32;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::DiscreteDiffusion),
                ModelStateSlot::DiscreteDiffusion(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `CalibrationStatsSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_calibration_stats(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    amax_tensor: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let amax = require_non_null(amax_tensor, "amax_tensor")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let slot = CalibrationStatsSlot::from_fp8_amax(amax.as_dense().clone());
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::CalibrationAndStats),
                ModelStateSlot::CalibrationAndStats(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Forks a `ModelStateContainer` with O(1) CoW (`deep == false`) or deep detach (`deep == true`).
#[no_mangle]
pub extern "C" fn synop_model_state_container_fork_branch(
    handle: *const SynopModelStateContainerHandle,
    deep: bool,
    out_forked: *mut *mut SynopModelStateContainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_forked, "out_forked")?;
        let ctx = cpu_ctx()?;
        let policy = if deep {
            StateForkPolicy::DeepDetachSequence
        } else {
            StateForkPolicy::ZeroCopyCowAll
        };
        let forked = h
            .inner
            .fork_branch(policy, if deep { Some(&ctx) } else { None })
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelStateContainerHandle { inner: forked }));
        Ok(())
    })
}
