use core::ffi::c_char;
use core::ptr::NonNull;
use std::collections::HashMap;
use synop_autograd::{OptimizerStateDict, ParamGroup};
use crate::firewall::{
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus, ffi_guard, require_non_null,
    require_non_null_mut, require_slice, require_slice_mut,
};

use super::types::{
    SynopOptimizerStateDictHandle, SynopParamGroupHandle, require_cstr, write_cstr_buf,
};

// ============================================================================
// 2. ParamGroup & OptimizerStateDict
// ============================================================================

/// Creates a `SynopParamGroupHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_param_group_new(
    param_indices: *const usize,
    count: usize,
    lr: f32,
    weight_decay: f32,
    out_handle: *mut *mut SynopParamGroupHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let idx = require_slice(param_indices, count, "param_indices")?;
        *out_slot = SynopParamGroupHandle::into_raw(ParamGroup {
            param_indices: idx.to_vec(),
            lr,
            weight_decay,
        });
        Ok(())
    })
}

/// Frees a `SynopParamGroupHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_param_group_free(handle: *mut SynopParamGroupHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopParamGroupHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_param_group_lr(
    handle: *const SynopParamGroupHandle,
    out_lr: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_lr, "out_lr")?;
        *out = h.inner.lr;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_param_group_weight_decay(
    handle: *const SynopParamGroupHandle,
    out_wd: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_wd, "out_wd")?;
        *out = h.inner.weight_decay;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_param_group_indices(
    handle: *const SynopParamGroupHandle,
    out_indices: *mut usize,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let src = &h.inner.param_indices;
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = src.len();
            }
        }
        if out_indices.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_indices and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_indices, cap, "out_indices")?;
        if cap < src.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {cap} < len {}", src.len()),
            ));
        }
        dst[..src.len()].copy_from_slice(src);
        Ok(())
    })
}

/// Creates an empty `SynopOptimizerStateDictHandle`.
#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_new(
    optimizer_type_cstr: *const c_char,
    step_count: u32,
    out_handle: *mut *mut SynopOptimizerStateDictHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let opt_type = require_cstr(optimizer_type_cstr, "optimizer_type_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopOptimizerStateDictHandle::into_raw(OptimizerStateDict {
            optimizer_type: opt_type.to_string(),
            step_count,
            tensors: HashMap::new(),
        });
        Ok(())
    })
}

/// Frees a `SynopOptimizerStateDictHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_free(handle: *mut SynopOptimizerStateDictHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `SynopOptimizerStateDictHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_optimizer_type(
    handle: *const SynopOptimizerStateDictHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&h.inner.optimizer_type, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_step_count(
    handle: *const SynopOptimizerStateDictHandle,
    out_step_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_step_count, "out_step_count")?;
        *out = h.inner.step_count;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_tensor_count(
    handle: *const SynopOptimizerStateDictHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.tensors.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_tensor_key_at(
    handle: *const SynopOptimizerStateDictHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mut keys: Vec<&String> = h.inner.tensors.keys().collect();
        keys.sort();
        let key = keys.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("state_dict key index {index} out of range (len={})", keys.len()),
            )
        })?;
        write_cstr_buf(key, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_autograd_state_dict_insert_tensor(
    handle: *mut SynopOptimizerStateDictHandle,
    key_cstr: *const c_char,
    dims: *const i64,
    rank: usize,
    values: *const f32,
    values_len: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let vals_s = require_slice(values, values_len, "values")?;
        h.inner
            .tensors
            .insert(key.to_string(), (dims_s.to_vec(), vals_s.to_vec()));
        Ok(())
    })
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_autograd_state_dict_get_tensor(
    handle: *const SynopOptimizerStateDictHandle,
    key_cstr: *const c_char,
    out_dims: *mut i64,
    dims_cap: usize,
    out_rank: *mut usize,
    out_values: *mut f32,
    values_cap: usize,
    out_values_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        let (shape, vals) = h.inner.tensors.get(key).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("tensor '{key}' not found in OptimizerStateDict"),
            )
        })?;
        if let Some(or) = NonNull::new(out_rank) {
            // SAFETY: `or` is non-null and writable per C API contract.
            unsafe {
                *or.as_ptr() = shape.len();
            }
        }
        if let Some(ol) = NonNull::new(out_values_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = vals.len();
            }
        }
        if !(out_dims.is_null() && dims_cap == 0) {
            let dst_d = require_slice_mut(out_dims, dims_cap, "out_dims")?;
            if dims_cap < shape.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("out_dims cap {dims_cap} < rank {}", shape.len()),
                ));
            }
            dst_d[..shape.len()].copy_from_slice(shape);
        }
        if !(out_values.is_null() && values_cap == 0) {
            let dst_v = require_slice_mut(out_values, values_cap, "out_values")?;
            if values_cap < vals.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("out_values cap {values_cap} < len {}", vals.len()),
                ));
            }
            dst_v[..vals.len()].copy_from_slice(vals);
        }
        Ok(())
    })
}

