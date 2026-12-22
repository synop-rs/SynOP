//! `InMemoryCheckpointStore` and `CheckpointSnapshot` C99 ABI.

use core::ffi::c_char;
use core::ptr::NonNull;
use std::collections::BTreeMap;
use synop_framework::{CheckpointMeta, CheckpointPort, CheckpointSnapshot, InMemoryCheckpointStore};
use crate::firewall::{
    ffi_guard, require_non_null, require_non_null_mut, require_slice, require_slice_mut,
    SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

use super::types::{
    SynopCheckpointMetaInfo, SynopCheckpointSnapshotHandle, SynopCheckpointStoreHandle,
    SynopMetricEntry, build_metric_map, copy_str_buf, map_fw_err, require_cstr, write_cstr_buf,
};

// ============================================================================
// 4. InMemoryCheckpointStore & CheckpointSnapshot
// ============================================================================

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_new(
    out_handle: *mut *mut SynopCheckpointStoreHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopCheckpointStoreHandle {
            inner: InMemoryCheckpointStore::new(),
        }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_free(
    handle: *mut SynopCheckpointStoreHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_checkpoint_store_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_framework_checkpoint_store_save(
    handle: *const SynopCheckpointStoreHandle,
    tag_cstr: *const c_char,
    step: usize,
    weight_generation: u64,
    param_names: *const *const c_char,
    param_ptrs: *const *const f32,
    param_lens: *const usize,
    param_count: usize,
    metric_keys: *const *const c_char,
    metric_vals: *const f64,
    metric_count: usize,
    out_tag_buf: *mut c_char,
    out_tag_cap: usize,
    out_tag_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tag = require_cstr(tag_cstr, "tag_cstr")?;
        let mut params = BTreeMap::new();
        if param_count > 0 {
            let names = require_slice(param_names, param_count, "param_names")?;
            let ptrs = require_slice(param_ptrs, param_count, "param_ptrs")?;
            let lens = require_slice(param_lens, param_count, "param_lens")?;
            for i in 0..param_count {
                let name = require_cstr(names[i], &format!("param_names[{i}]"))?;
                let vals = require_slice(ptrs[i], lens[i], &format!("param_ptrs[{i}]"))?;
                params.insert(name.to_owned(), vals.to_vec());
            }
        }
        let metrics = build_metric_map(metric_keys, metric_vals, metric_count)?;
        let snap = CheckpointSnapshot {
            meta: CheckpointMeta {
                step,
                tag: tag.to_owned(),
                weight_generation,
                metrics,
            },
            params,
            extras: BTreeMap::new(),
        };
        let saved = h.inner.save(&snap).map_err(map_fw_err)?;
        if !out_tag_buf.is_null() || !out_tag_len.is_null() {
            write_cstr_buf(&saved, out_tag_buf, out_tag_cap, out_tag_len)?;
        }
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_load(
    handle: *const SynopCheckpointStoreHandle,
    tag_cstr: *const c_char,
    out_snapshot: *mut *mut SynopCheckpointSnapshotHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tag = require_cstr(tag_cstr, "tag_cstr")?;
        let out_slot = require_non_null_mut(out_snapshot, "out_snapshot")?;
        let snap = h.inner.load(tag).map_err(map_fw_err)?;
        *out_slot = Box::into_raw(Box::new(SynopCheckpointSnapshotHandle { inner: snap }));
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_list_tags_count(
    handle: *const SynopCheckpointStoreHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let tags = h.inner.list_tags().map_err(map_fw_err)?;
        *out = tags.len();
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_store_list_tag_at(
    handle: *const SynopCheckpointStoreHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tags = h.inner.list_tags().map_err(map_fw_err)?;
        let tag = tags.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("tag index {index} out of range (len={})", tags.len()),
            )
        })?;
        write_cstr_buf(tag, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_free(
    handle: *mut SynopCheckpointSnapshotHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `synop_framework_checkpoint_store_load`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_meta(
    handle: *const SynopCheckpointSnapshotHandle,
    out_meta: *mut SynopCheckpointMetaInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_meta, "out_meta")?;
        *out = SynopCheckpointMetaInfo {
            step: h.inner.meta.step as u64,
            weight_generation: h.inner.meta.weight_generation,
            param_count: h.inner.params.len() as u32,
            metric_count: h.inner.meta.metrics.len() as u32,
            extra_count: h.inner.extras.len() as u32,
            _pad0: 0,
            tag: copy_str_buf::<128>(&h.inner.meta.tag),
        };
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_param_name_at(
    handle: *const SynopCheckpointSnapshotHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (name, _) = h.inner.params.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("param index {index} out of range (len={})", h.inner.params.len()),
            )
        })?;
        write_cstr_buf(name, out_buf, cap, out_len)
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_param_copy_at(
    handle: *const SynopCheckpointSnapshotHandle,
    index: usize,
    out_data: *mut f32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let (_, vals) = h.inner.params.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("param index {index} out of range (len={})", h.inner.params.len()),
            )
        })?;
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = vals.len();
            }
        }
        if out_data.is_null() && cap == 0 {
            if out_len.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "both out_data and out_len are null".to_string(),
                ));
            }
            return Ok(());
        }
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vals.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < param len {}", vals.len()),
            ));
        }
        dst[..vals.len()].copy_from_slice(vals);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_framework_checkpoint_snapshot_metric_at(
    handle: *const SynopCheckpointSnapshotHandle,
    index: usize,
    out_entry: *mut SynopMetricEntry,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_entry, "out_entry")?;
        let (k, &v) = h.inner.meta.metrics.scalars.iter().nth(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "metric index {index} out of range (len={})",
                    h.inner.meta.metrics.len()
                ),
            )
        })?;
        *out = SynopMetricEntry {
            value: v,
            key: copy_str_buf::<64>(k),
        };
        Ok(())
    })
}
