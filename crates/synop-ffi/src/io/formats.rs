//! Safetensors v1 and GGUF v3 C99 ABI.

use core::ffi::c_char;
use core::ptr::NonNull;
use synop_compute::DenseTensor;
use synop_dtype::ScalarDType;
use synop_io::gguf::{
    ggml_tensor_byte_len as rust_ggml_tensor_byte_len,
    ggml_type_to_storage_format as rust_ggml_type_to_storage_format,
};
use synop_io::{
    deserialize_safetensors as rust_deserialize_safetensors,
    load_safetensors as rust_load_safetensors, save_safetensors as rust_save_safetensors,
    serialize_safetensors as rust_serialize_safetensors,
    serialize_safetensors_with_metadata as rust_serialize_safetensors_with_metadata, GgufWriter,
    GGML_TYPE_BF16, GGML_TYPE_F16, GGML_TYPE_F32, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_0,
    GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};
use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice, FfiResult,
    SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
};
use crate::{cpu_ctx, SynopTensorHandle};

use super::types::{
    SynopGgmlConstants, SynopGgufFileHandle, SynopGgufTensorInfo, SynopGgufWriterHandle,
    SynopSafetensorsBundleHandle, copy_str_buf, map_io_err, require_cstr, write_bytes_buf,
    write_cstr_buf,
};

// ============================================================================
// 1. Safetensors v1
// ============================================================================

fn collect_safetensors_inputs<'a>(
    names: *const *const c_char,
    tensors: *const *const SynopTensorHandle,
    count: usize,
    meta_keys: *const *const c_char,
    meta_vals: *const *const c_char,
    meta_count: usize,
) -> FfiResult<(Vec<(&'a str, DenseTensor)>, Vec<(&'a str, &'a str)>)> {
    let name_ptrs = require_slice(names, count, "names")?;
    let tensor_ptrs = require_slice(tensors, count, "tensors")?;
    let mut named_tensors = Vec::with_capacity(count);
    for (i, (&np, &tp)) in name_ptrs.iter().zip(tensor_ptrs.iter()).enumerate() {
        let n = require_cstr(np, &format!("names[{i}]"))?;
        let h = require_non_null(tp, &format!("tensors[{i}]"))?;
        named_tensors.push((n, h.as_dense().clone()));
    }
    let mut meta_pairs = Vec::with_capacity(meta_count);
    if meta_count > 0 {
        let mk_ptrs = require_slice(meta_keys, meta_count, "meta_keys")?;
        let mv_ptrs = require_slice(meta_vals, meta_count, "meta_vals")?;
        for (i, (&kp, &vp)) in mk_ptrs.iter().zip(mv_ptrs.iter()).enumerate() {
            let k = require_cstr(kp, &format!("meta_keys[{i}]"))?;
            let v = require_cstr(vp, &format!("meta_vals[{i}]"))?;
            meta_pairs.push((k, v));
        }
    }
    Ok((named_tensors, meta_pairs))
}

/// Serializes named `SynopTensorHandle`s (`F32`/`BF16`) with optional metadata to Safetensors v1 bytes.
/// Passing `out_bytes == NULL && cap == 0` writes the required byte length into `out_len`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_io_serialize_safetensors(
    names: *const *const c_char,
    tensors: *const *const SynopTensorHandle,
    count: usize,
    meta_keys: *const *const c_char,
    meta_vals: *const *const c_char,
    meta_count: usize,
    out_bytes: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let (owned, meta_pairs) =
            collect_safetensors_inputs(names, tensors, count, meta_keys, meta_vals, meta_count)?;
        let refs: Vec<(&str, &DenseTensor)> = owned.iter().map(|(k, v)| (*k, v)).collect();
        let ctx = cpu_ctx()?;
        let bytes = if meta_pairs.is_empty() {
            rust_serialize_safetensors(&refs, &ctx).map_err(map_io_err)?
        } else {
            rust_serialize_safetensors_with_metadata(&refs, &meta_pairs, &ctx)
                .map_err(map_io_err)?
        };
        write_bytes_buf(&bytes, out_bytes, cap, out_len)
    })
}

/// Deserializes Safetensors v1 bytes into an opaque `SynopSafetensorsBundleHandle`.
#[no_mangle]
pub extern "C" fn synop_io_deserialize_safetensors(
    data: *const u8,
    len: usize,
    out_bundle: *mut *mut SynopSafetensorsBundleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_bundle, "out_bundle")?;
        let slice = require_slice(data, len, "data")?;
        let ctx = cpu_ctx()?;
        let map = rust_deserialize_safetensors(slice, &ctx).map_err(map_io_err)?;
        *out_slot = SynopSafetensorsBundleHandle::into_raw(map);
        Ok(())
    })
}

/// Serializes and writes named tensors to a Safetensors v1 file on disk at `path_cstr`.
#[no_mangle]
pub extern "C" fn synop_io_save_safetensors(
    path_cstr: *const c_char,
    names: *const *const c_char,
    tensors: *const *const SynopTensorHandle,
    count: usize,
    meta_keys: *const *const c_char,
    meta_vals: *const *const c_char,
    meta_count: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let (owned, meta_pairs) =
            collect_safetensors_inputs(names, tensors, count, meta_keys, meta_vals, meta_count)?;
        let refs: Vec<(&str, &DenseTensor)> = owned.iter().map(|(k, v)| (*k, v)).collect();
        let ctx = cpu_ctx()?;
        if meta_pairs.is_empty() {
            rust_save_safetensors(path, &refs, &ctx).map_err(map_io_err)?;
        } else {
            let bytes = rust_serialize_safetensors_with_metadata(&refs, &meta_pairs, &ctx)
                .map_err(map_io_err)?;
            std::fs::write(path, bytes)
                .map_err(|e| (SYNOP_ERR_COMPUTE, format!("save_safetensors write failed: {e}")))?;
        }
        Ok(())
    })
}

/// Memory-maps and loads a Safetensors v1 file from `path_cstr` into a `SynopSafetensorsBundleHandle`.
#[no_mangle]
pub extern "C" fn synop_io_load_safetensors(
    path_cstr: *const c_char,
    out_bundle: *mut *mut SynopSafetensorsBundleHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out_slot = require_non_null_mut(out_bundle, "out_bundle")?;
        let ctx = cpu_ctx()?;
        let map = rust_load_safetensors(path, &ctx).map_err(map_io_err)?;
        *out_slot = SynopSafetensorsBundleHandle::into_raw(map);
        Ok(())
    })
}

/// Frees a `SynopSafetensorsBundleHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_io_bundle_free(handle: *mut SynopSafetensorsBundleHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopSafetensorsBundleHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the number of tensors stored in a Safetensors bundle.
#[no_mangle]
pub extern "C" fn synop_io_bundle_len(
    handle: *const SynopSafetensorsBundleHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.sorted_keys.len();
        Ok(())
    })
}

/// Writes the sorted UTF-8 tensor key at `index` into `out_buf` (NUL-terminated).
#[no_mangle]
pub extern "C" fn synop_io_bundle_key_at(
    handle: *const SynopSafetensorsBundleHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = h.sorted_keys.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "bundle key index {index} out of range (len={})",
                    h.sorted_keys.len()
                ),
            )
        })?;
        write_cstr_buf(key, out_buf, cap, out_len)
    })
}

/// Clones the tensor named `name_cstr` from the bundle into a new `SynopTensorHandle`.
#[no_mangle]
pub extern "C" fn synop_io_bundle_get_tensor(
    handle: *const SynopSafetensorsBundleHandle,
    name_cstr: *const c_char,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let tensor = h.map.get(name).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("tensor '{name}' not found in safetensors bundle"),
            )
        })?;
        *out_slot = SynopTensorHandle::into_raw(tensor.clone());
        Ok(())
    })
}

// ============================================================================
// 2. GGUF v3
// ============================================================================

/// Populates `SynopGgmlConstants` with upstream `GGML_TYPE_*` numeric tags.
#[no_mangle]
pub extern "C" fn synop_io_ggml_constants(out: *mut SynopGgmlConstants) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        *out_ref = SynopGgmlConstants {
            f32: GGML_TYPE_F32,
            f16: GGML_TYPE_F16,
            bf16: GGML_TYPE_BF16,
            q4_0: GGML_TYPE_Q4_0,
            q8_0: GGML_TYPE_Q8_0,
            q4_k: GGML_TYPE_Q4_K,
            q5_k: GGML_TYPE_Q5_K,
            q6_k: GGML_TYPE_Q6_K,
            iq2_xxs: GGML_TYPE_IQ2_XXS,
        };
        Ok(())
    })
}

/// Maps a numeric `ggml_type` tag to its `StorageFormat` debug string (sets `*out_found = false` if unknown).
#[no_mangle]
pub extern "C" fn synop_io_ggml_type_to_storage_format(
    ggml_type: u32,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match rust_ggml_type_to_storage_format(ggml_type) {
            Some(sf) => {
                *found_ref = true;
                let text = format!("{sf:?}");
                write_cstr_buf(&text, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Computes the serialized byte length of a GGML tensor of `numel` elements.
#[no_mangle]
pub extern "C" fn synop_io_ggml_tensor_byte_len(
    ggml_type: u32,
    numel: u64,
    out_byte_len: *mut u64,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let byte_ref = require_non_null_mut(out_byte_len, "out_byte_len")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match rust_ggml_tensor_byte_len(ggml_type, numel) {
            Some(n) => {
                *byte_ref = n as u64;
                *found_ref = true;
            }
            None => {
                *byte_ref = 0;
                *found_ref = false;
            }
        }
        Ok(())
    })
}

/// Creates a new empty `SynopGgufWriterHandle`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_new(
    out_handle: *mut *mut SynopGgufWriterHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopGgufWriterHandle::into_raw(GgufWriter::new());
        Ok(())
    })
}

/// Frees a `SynopGgufWriterHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_free(handle: *mut SynopGgufWriterHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopGgufWriterHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Appends a UTF-8 string metadata entry to a GGUF writer.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_add_meta_str(
    handle: *mut SynopGgufWriterHandle,
    key_cstr: *const c_char,
    val_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        let val = require_cstr(val_cstr, "val_cstr")?;
        h.inner.add_meta_str(key, val);
        Ok(())
    })
}

/// Appends a `u32` metadata entry to a GGUF writer.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_add_meta_u32(
    handle: *mut SynopGgufWriterHandle,
    key_cstr: *const c_char,
    val: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        h.inner.add_meta_u32(key, val);
        Ok(())
    })
}

/// Appends an `f32` metadata entry to a GGUF writer.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_add_meta_f32(
    handle: *mut SynopGgufWriterHandle,
    key_cstr: *const c_char,
    val: f32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        if !val.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite GGUF f32 metadata for key '{key}'"),
            ));
        }
        h.inner.add_meta_f32(key, val);
        Ok(())
    })
}

/// Appends a `bool` metadata entry to a GGUF writer.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_add_meta_bool(
    handle: *mut SynopGgufWriterHandle,
    key_cstr: *const c_char,
    val: bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let key = require_cstr(key_cstr, "key_cstr")?;
        h.inner.add_meta_bool(key, val);
        Ok(())
    })
}

/// Appends a dense `F32` or `BF16` `SynopTensorHandle` to a GGUF writer.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_add_dense_tensor(
    handle: *mut SynopGgufWriterHandle,
    name_cstr: *const c_char,
    tensor: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let ht = require_non_null(tensor, "tensor")?;
        let ctx = cpu_ctx()?;
        let t = ht.as_dense();
        let dims: Vec<u64> = t.dims()[..t.rank()].iter().map(|&d| d as u64).collect();
        match t.dtype() {
            ScalarDType::F32 => {
                let vals = t.to_f32_vec(&ctx).map_err(map_compute_err)?;
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                h.inner.add_tensor(name, dims, GGML_TYPE_F32, bytes);
                Ok(())
            }
            ScalarDType::BF16 => {
                let vals = t.to_bf16_vec(&ctx).map_err(map_compute_err)?;
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                h.inner.add_tensor(name, dims, GGML_TYPE_BF16, bytes);
                Ok(())
            }
            other => Err((
                SYNOP_ERR_INVALID_ARG,
                format!("gguf add_dense_tensor supports F32/BF16, got {other:?}"),
            )),
        }
    })
}

/// Finalizes the GGUF v3 binary stream into `out_bytes[0..cap]`.
/// Passing `out_bytes == NULL && cap == 0` queries the required byte length in `out_len`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_finish_bytes(
    handle: *const SynopGgufWriterHandle,
    out_bytes: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let bytes = h.inner.finish_bytes();
        write_bytes_buf(&bytes, out_bytes, cap, out_len)
    })
}

/// Writes the finalized GGUF v3 file directly to disk at `path_cstr`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_writer_save(
    handle: *const SynopGgufWriterHandle,
    path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        h.inner.save(path).map_err(map_io_err)
    })
}

/// Parses a GGUF v3 byte buffer into an opaque `SynopGgufFileHandle`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_parse(
    data: *const u8,
    len: usize,
    out_handle: *mut *mut SynopGgufFileHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let slice = require_slice(data, len, "data")?;
        *out_slot = SynopGgufFileHandle::from_raw(slice.to_vec())?;
        Ok(())
    })
}

/// Loads and parses a GGUF v3 file from disk at `path_cstr`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_load(
    path_cstr: *const c_char,
    out_handle: *mut *mut SynopGgufFileHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let raw = std::fs::read(path)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("gguf load failed: {e}")))?;
        *out_slot = SynopGgufFileHandle::from_raw(raw)?;
        Ok(())
    })
}

/// Frees a `SynopGgufFileHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_free(handle: *mut SynopGgufFileHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopGgufFileHandle::from_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the GGUF format version (2 or 3).
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_version(
    handle: *const SynopGgufFileHandle,
    out_version: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_version, "out_version")?;
        *out = h.version;
        Ok(())
    })
}

/// Queries the 32-byte aligned byte offset of the tensor data section inside the GGUF file.
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_data_section_offset(
    handle: *const SynopGgufFileHandle,
    out_offset: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_offset, "out_offset")?;
        *out = h.data_section_offset;
        Ok(())
    })
}

/// Queries the number of tensors declared in the GGUF file header.
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_tensor_count(
    handle: *const SynopGgufFileHandle,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.tensors.len();
        Ok(())
    })
}

/// Populates `SynopGgufTensorInfo` for the tensor at `index`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_tensor_info_at(
    handle: *const SynopGgufFileHandle,
    index: usize,
    out_info: *mut SynopGgufTensorInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let info = h.tensors.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "gguf tensor index {index} out of range (len={})",
                    h.tensors.len()
                ),
            )
        })?;
        let mut dims = [0u64; 8];
        let copy_rank = info.dims.len().min(8);
        dims[..copy_rank].copy_from_slice(&info.dims[..copy_rank]);
        let sf_str = info
            .storage_format
            .map(|sf| format!("{sf:?}"))
            .unwrap_or_default();
        *out = SynopGgufTensorInfo {
            dims,
            offset: info.offset,
            byte_len: info.byte_len as u64,
            rank: info.dims.len() as u32,
            ggml_type: info.ggml_type,
            has_storage_format: u8::from(info.storage_format.is_some()),
            _pad0: [0u8; 7],
            name: copy_str_buf(&info.name),
            storage_format: copy_str_buf(&sf_str),
        };
        Ok(())
    })
}

/// Copies the raw payload bytes of tensor `name_cstr` from a GGUF file into `out_bytes[0..cap]`.
/// Passing `out_bytes == NULL && cap == 0` queries the byte length in `out_len`.
#[no_mangle]
pub extern "C" fn synop_io_gguf_file_tensor_bytes(
    handle: *const SynopGgufFileHandle,
    name_cstr: *const c_char,
    out_bytes: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let info = h.tensors.iter().find(|t| t.name == name).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("tensor '{name}' not found in GGUF file"),
            )
        })?;
        let start = h
            .data_section_offset
            .checked_add(info.offset as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "GGUF tensor offset overflow".to_string()))?;
        let end = start
            .checked_add(info.byte_len)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "GGUF tensor end overflow".to_string()))?;
        let slice = h.raw.get(start..end).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("GGUF tensor '{name}' range [{start}..{end}) out of bounds"),
            )
        })?;
        write_bytes_buf(slice, out_bytes, cap, out_len)
    })
}
