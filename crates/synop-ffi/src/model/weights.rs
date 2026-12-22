use core::ffi::c_char;
use core::ptr::NonNull;

use synop_compute::DenseTensor;
use synop_dtype::ScalarDType;
use synop_model::{
    AdapterId, AdapterKind, AdapterLayerWeights, AdapterSlot, AdapterWeightSpec,
    AliasGroupVerifier, ParamPathId, ScopedAdapterOverlay,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null,
    require_non_null_mut, require_slice,
};

use super::types::{
    SynopModelAdapterBankHandle, SynopModelAdapterLayerWeightsHandle, SynopModelBoundRuntimeHandle,
    SynopModelWeightBankHandle, map_model_err, optional_cstr, parse_net_role, require_cstr,
    write_cstr_buf,
};

// ============================================================================
// 2. WeightBank, AdapterLayerWeights, AdapterBank & BoundModelRuntime
// ============================================================================

/// Frees a `SynopModelWeightBankHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_free(handle: *mut SynopModelWeightBankHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_create_weight_bank`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the generation epoch of a `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_epoch(
    handle: *const SynopModelWeightBankHandle,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        *out = h.inner.epoch();
        Ok(())
    })
}

/// Queries total physical weight bytes held by a `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_total_physical_bytes(
    handle: *const SynopModelWeightBankHandle,
    out_bytes: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bytes, "out_bytes")?;
        *out = h.inner.total_physical_bytes();
        Ok(())
    })
}

/// Verifies completeness and alias-group integrity of a `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_verify_complete(
    handle: *const SynopModelWeightBankHandle,
    out_ok: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ok, "out_ok")?;
        h.inner.verify_complete().map_err(map_model_err)?;
        let slots: Vec<Option<DenseTensor>> = h
            .inner
            .registry()
            .path_registry()
            .params()
            .iter()
            .map(|p| h.inner.get(p.id).cloned())
            .collect();
        AliasGroupVerifier::verify_all_groups(h.inner.registry(), &slots)
            .map_err(map_model_err)?;
        *out = true;
        Ok(())
    })
}

/// Constructs LoRA `AdapterLayerWeights` for `path_index`.
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_lora(
    path_index: u32,
    lora_a: *const SynopTensorHandle,
    lora_b: *const SynopTensorHandle,
    rank: u16,
    alpha: f32,
    out_handle: *mut *mut SynopModelAdapterLayerWeightsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let la = require_non_null(lora_a, "lora_a")?.as_dense();
        let lb = require_non_null(lora_b, "lora_b")?.as_dense();
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !alpha.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, "LoRA alpha must be finite".to_string()));
        }
        if la.rank() < 2 || lb.rank() < 2 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "LoRA matrices lora_a and lora_b must have rank >= 2".to_string(),
            ));
        }
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid path_index".to_string()))?;
        let spec = AdapterWeightSpec::lora(
            pid,
            rank,
            la.dims()[1] as u32,
            lb.dims()[0] as u32,
            alpha,
            ScalarDType::F32,
        );
        let inner =
            AdapterLayerWeights::new_lora(spec, la.clone(), lb.clone()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelAdapterLayerWeightsHandle { inner }));
        Ok(())
    })
}

/// Constructs Steering-vector `AdapterLayerWeights` for `path_index`.
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_steering(
    path_index: u32,
    vector: *const SynopTensorHandle,
    alpha: f32,
    out_handle: *mut *mut SynopModelAdapterLayerWeightsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let vr = require_non_null(vector, "vector")?.as_dense();
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !alpha.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "steering alpha must be finite".to_string(),
            ));
        }
        if vr.rank() < 1 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "steering vector must have rank >= 1".to_string(),
            ));
        }
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid path_index".to_string()))?;
        let spec =
            AdapterWeightSpec::steering(pid, vr.dims()[0] as u32, alpha, ScalarDType::F32);
        let inner =
            AdapterLayerWeights::new_steering(spec, vr.clone()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelAdapterLayerWeightsHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelAdapterLayerWeightsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_free(
    handle: *mut SynopModelAdapterLayerWeightsHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_adapter_layer_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Composes `AdapterLayerWeights` onto `base_weight` without mutating the base weight tensor.
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_apply(
    handle: *const SynopModelAdapterLayerWeightsHandle,
    base_weight: *const SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let bw = require_non_null(base_weight, "base_weight")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .compose_onto_base(&ctx, bw.as_dense())
            .map_err(map_model_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Frees a `SynopModelAdapterBankHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_free(handle: *mut SynopModelAdapterBankHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_create_adapter_bank`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the number of resident adapters in the `AdapterBank` snapshot.
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_adapter_count(
    handle: *const SynopModelAdapterBankHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.load_snapshot().adapter_count() as u32;
        Ok(())
    })
}

/// Registers an adapter slot into the `AdapterBank` and writes the new epoch into `out_epoch`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_adapter_bank_register_adapter(
    handle: *const SynopModelAdapterBankHandle,
    adapter_id: u32,
    name_cstr: *const c_char,
    role_cstr: *const c_char,
    kind_cstr: *const c_char,
    layers: *const *const SynopModelAdapterLayerWeightsHandle,
    layer_count: usize,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let kind_str = optional_cstr(kind_cstr, "kind_cstr")?.unwrap_or("lora");
        let layer_ptrs = require_slice(layers, layer_count, "layers")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "adapter_id must be > 0".to_string()))?;
        let ak = match kind_str.to_ascii_lowercase().as_str() {
            "lora" => AdapterKind::LoRa,
            "dora" => AdapterKind::DoRa,
            "steering" => AdapterKind::Steering,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown AdapterKind '{other}' (expected lora/dora/steering)"),
                ))
            }
        };
        let mut lvec = Vec::with_capacity(layer_count);
        for (i, &lp) in layer_ptrs.iter().enumerate() {
            let lh = require_non_null(lp, &format!("layers[{i}]"))?;
            lvec.push(lh.inner.clone());
        }
        let slot = AdapterSlot::new(aid, name.to_string(), ak, role, lvec).map_err(map_model_err)?;
        *out = h.inner.register_adapter(slot).map_err(map_model_err)?;
        Ok(())
    })
}

/// Atomically swaps the active adapter (`has_adapter_id == false` clears active adapter).
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_swap_active_adapter(
    handle: *const SynopModelAdapterBankHandle,
    has_adapter_id: bool,
    adapter_id: u32,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        let aid = if has_adapter_id {
            Some(
                AdapterId::new(adapter_id)
                    .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "adapter_id must be > 0".to_string()))?,
            )
        } else {
            None
        };
        let _scoped: ScopedAdapterOverlay =
            h.inner.scoped_overlay(aid).map_err(map_model_err)?;
        *out = h.inner.swap_active_adapter(aid).map_err(map_model_err)?;
        Ok(())
    })
}

/// Unloads an adapter from the `AdapterBank` and writes the new epoch into `out_epoch`.
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_unload_adapter(
    handle: *const SynopModelAdapterBankHandle,
    adapter_id: u32,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "adapter_id must be > 0".to_string()))?;
        *out = h.inner.unload_adapter(aid).map_err(map_model_err)?;
        Ok(())
    })
}

/// Frees a `SynopModelBoundRuntimeHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_bound_runtime_free(handle: *mut SynopModelBoundRuntimeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_create_bound_runtime`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the bound runtime's `model_id` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_bound_runtime_model_id(
    handle: *const SynopModelBoundRuntimeHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&h.inner.instance().card().model_id, out_buf, cap, out_len)
    })
}

/// Queries the resident adapter count exposed by a `BoundModelRuntime`.
#[no_mangle]
pub extern "C" fn synop_model_bound_runtime_adapter_count(
    handle: *const SynopModelBoundRuntimeHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.adapter_bank().load_snapshot().adapter_count() as u32;
        Ok(())
    })
}
