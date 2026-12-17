//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 2 Checkpoint & Data I/O
//! (`synop-io`, 29/29 `pub use` parity).
//!
//! Exposes Safetensors v1, GGUF v3, zero-copy OS `MmapFile`, and multi-worker
//! `ParallelDataLoader` / `SamplerKind` primitives behind `crate::firewall::ffi_guard`,
//! `NonNull` / `CStr` / slice validation, fixed-layout `#[repr(C)]` POD structs, and
//! 8-byte opaque RAII handles (`SynopSafetensorsBundleHandle`, `SynopGgufWriterHandle`,
//! `SynopGgufFileHandle`, `SynopMmapFileHandle`).

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::collections::HashMap;
use std::sync::Arc;

use synop_compute::DenseTensor;
use synop_dtype::ScalarDType;
use synop_io::gguf::{
    ggml_tensor_byte_len as rust_ggml_tensor_byte_len,
    ggml_type_to_storage_format as rust_ggml_type_to_storage_format,
};
use synop_io::{
    build_sample_indices as rust_build_sample_indices,
    deserialize_safetensors as rust_deserialize_safetensors,
    load_safetensors as rust_load_safetensors, save_safetensors as rust_save_safetensors,
    serialize_safetensors as rust_serialize_safetensors,
    serialize_safetensors_with_metadata as rust_serialize_safetensors_with_metadata,
    DataLoaderConfig, GgufFile, GgufMetaValue, GgufTensorInfo, GgufWriter, IoError, MapDataset,
    MmapFile, ParallelDataLoader, SamplerKind, VecDataset, GGML_TYPE_BF16, GGML_TYPE_F16,
    GGML_TYPE_F32, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
};
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_io_err(e: IoError) -> (SynopStatus, String) {
    match e {
        IoError::InvalidFormat(msg) => (SYNOP_ERR_INVALID_ARG, msg),
        IoError::Io(ioe) => (SYNOP_ERR_COMPUTE, ioe.to_string()),
        IoError::Compute(ce) => map_compute_err(ce),
    }
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null; caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

#[inline]
fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    if out_buf.is_null() && buf_cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

#[inline]
fn write_bytes_buf(
    src: &[u8],
    out_bytes: *mut u8,
    cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if out_bytes.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_bytes and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_bytes, cap, "out_bytes")?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_bytes capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD GGML tensor type constants (`36` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGgmlConstants {
    pub f32: u32,
    pub f16: u32,
    pub bf16: u32,
    pub q4_0: u32,
    pub q8_0: u32,
    pub q4_k: u32,
    pub q5_k: u32,
    pub q6_k: u32,
    pub iq2_xxs: u32,
}

/// C99 POD tensor descriptor from a parsed GGUF v3 file (`288` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopGgufTensorInfo {
    pub dims: [u64; 8],
    pub offset: u64,
    pub byte_len: u64,
    pub rank: u32,
    pub ggml_type: u32,
    pub has_storage_format: u8,
    pub _pad0: [u8; 7],
    pub name: [u8; 128],
    pub storage_format: [u8; 64],
}

/// C99 POD format catalog & compile-time witness anchoring all 29 `synop-io` `pub use` symbols
/// (`60` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopIoFormatCatalog {
    pub ggml_type_f32: u32,
    pub ggml_type_f16: u32,
    pub ggml_type_bf16: u32,
    pub ggml_type_q4_0: u32,
    pub ggml_type_q8_0: u32,
    pub ggml_type_q4_k: u32,
    pub ggml_type_q5_k: u32,
    pub ggml_type_q6_k: u32,
    pub ggml_type_iq2_xxs: u32,
    pub gguf_tensor_info_bytes: u32,
    pub gguf_meta_value_bytes: u32,
    pub dataloader_config_bytes: u32,
    pub sampler_kind_bytes: u32,
    pub mmap_file_bytes: u32,
    pub pub_use_symbol_count: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopGgmlConstants>() == 36);
    assert!(!core::mem::needs_drop::<SynopGgmlConstants>());
    assert!(core::mem::size_of::<SynopGgufTensorInfo>() == 288);
    assert!(!core::mem::needs_drop::<SynopGgufTensorInfo>());
    assert!(core::mem::size_of::<SynopIoFormatCatalog>() == 60);
    assert!(!core::mem::needs_drop::<SynopIoFormatCatalog>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

/// Opaque 8-byte C handle owning a deserialized Safetensors v1 tensor map.
pub struct SynopSafetensorsBundleHandle {
    map: HashMap<String, DenseTensor>,
    sorted_keys: Vec<String>,
}

impl SynopSafetensorsBundleHandle {
    fn into_raw(map: HashMap<String, DenseTensor>) -> *mut Self {
        let mut sorted_keys: Vec<String> = map.keys().cloned().collect();
        sorted_keys.sort();
        Box::into_raw(Box::new(Self { map, sorted_keys }))
    }
}

/// Opaque 8-byte C handle owning a `synop_io::GgufWriter`.
pub struct SynopGgufWriterHandle {
    inner: GgufWriter,
}

impl SynopGgufWriterHandle {
    fn into_raw(inner: GgufWriter) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a parsed GGUF v3 file and its backing byte buffer.
pub struct SynopGgufFileHandle {
    version: u32,
    data_section_offset: usize,
    _metadata: HashMap<String, GgufMetaValue>,
    tensors: Vec<GgufTensorInfo>,
    raw: Vec<u8>,
}

impl SynopGgufFileHandle {
    fn from_raw(raw: Vec<u8>) -> FfiResult<*mut Self> {
        let parsed = GgufFile::parse(&raw).map_err(map_io_err)?;
        Ok(Box::into_raw(Box::new(Self {
            version: parsed.version,
            data_section_offset: parsed.data_section_offset,
            _metadata: parsed.metadata,
            tensors: parsed.tensors,
            raw,
        })))
    }
}

/// Opaque 8-byte C handle owning a read-only OS memory-mapped `synop_io::MmapFile`.
pub struct SynopMmapFileHandle {
    inner: MmapFile,
}

impl SynopMmapFileHandle {
    fn into_raw(inner: MmapFile) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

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

// ============================================================================
// 3. Zero-Copy OS `MmapFile`
// ============================================================================

/// Opens a file read-only via OS `mmap` (`MAP_PRIVATE | PROT_READ`).
#[no_mangle]
pub extern "C" fn synop_io_mmap_open(
    path_cstr: *const c_char,
    out_handle: *mut *mut SynopMmapFileHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = MmapFile::open(path)
            .map_err(|e| (SYNOP_ERR_COMPUTE, format!("mmap open failed: {e}")))?;
        *out_slot = SynopMmapFileHandle::into_raw(inner);
        Ok(())
    })
}

/// Unmaps and frees a `SynopMmapFileHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_io_mmap_free(handle: *mut SynopMmapFileHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopMmapFileHandle::into_raw`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the byte length of a mapped file.
#[no_mangle]
pub extern "C" fn synop_io_mmap_len(
    handle: *const SynopMmapFileHandle,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_len, "out_len")?;
        *out = h.inner.len();
        Ok(())
    })
}

/// Queries whether the mapped file has zero length.
#[no_mangle]
pub extern "C" fn synop_io_mmap_is_empty(
    handle: *const SynopMmapFileHandle,
    out_empty: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_empty, "out_empty")?;
        *out = h.inner.is_empty();
        Ok(())
    })
}

/// Copies up to `length` bytes starting at `offset` from the mapped file into `out_bytes[0..cap]`.
/// Passing `length == SIZE_MAX` reads through EOF; passing `out_bytes == NULL && cap == 0` queries
/// the slice length in `out_read_len`.
#[no_mangle]
pub extern "C" fn synop_io_mmap_read_bytes(
    handle: *const SynopMmapFileHandle,
    offset: usize,
    length: usize,
    out_bytes: *mut u8,
    cap: usize,
    out_read_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let bytes = h.inner.as_bytes();
        if offset > bytes.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("mmap offset {offset} out of bounds (len={})", bytes.len()),
            ));
        }
        let end = if length == usize::MAX {
            bytes.len()
        } else {
            offset.saturating_add(length).min(bytes.len())
        };
        write_bytes_buf(&bytes[offset..end], out_bytes, cap, out_read_len)
    })
}

// ============================================================================
// 4. Parallel DataLoader & Samplers
// ============================================================================

/// Generates deterministic sample indices for `sequential`, `philox_shuffle`, or `distributed_shard`.
/// Passing `out_indices == NULL && cap == 0` queries the index count in `out_len`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_io_build_sample_indices(
    dataset_len: usize,
    sampler_cstr: *const c_char,
    seed: u64,
    epoch: u64,
    world_size: usize,
    rank: usize,
    shuffle: bool,
    drop_last: bool,
    out_indices: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = optional_cstr(sampler_cstr, "sampler_cstr")?.unwrap_or("sequential");
        let sk = match s.to_ascii_lowercase().as_str() {
            "sequential" => SamplerKind::Sequential,
            "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle { seed, epoch },
            "distributed" | "distributed_shard" => {
                if world_size == 0 || rank >= world_size {
                    return Err((
                        SYNOP_ERR_INVALID_ARG,
                        format!(
                            "invalid distributed shard geometry: rank={rank}, world_size={world_size}"
                        ),
                    ));
                }
                SamplerKind::DistributedShard {
                    world_size,
                    rank,
                    seed,
                    epoch,
                    shuffle,
                    drop_last,
                }
            }
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "unknown sampler '{other}' (expected sequential/philox_shuffle/distributed_shard)"
                    ),
                ))
            }
        };
        let indices = rust_build_sample_indices(dataset_len, sk);
        if let Some(ol) = NonNull::new(out_len) {
            // SAFETY: `ol` is non-null and writable per C API contract.
            unsafe {
                *ol.as_ptr() = indices.len();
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
        if cap < indices.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_indices capacity {cap} < required {}", indices.len()),
            ));
        }
        for (slot, idx) in dst.iter_mut().zip(indices.into_iter()) {
            *slot = idx as u32;
        }
        Ok(())
    })
}

/// Executes `ParallelDataLoader` over `0..dataset_len` and returns flattened batch indices plus
/// CSR-style `out_batch_offsets[0..num_batches + 1]`.
/// Passing `out_flat_indices == NULL && flat_cap == 0 && out_batch_offsets == NULL && offsets_cap == 0`
/// queries `out_flat_len` and `out_num_batches`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_io_parallel_batch_indices(
    dataset_len: usize,
    batch_size: usize,
    num_workers: usize,
    drop_last: bool,
    sampler_cstr: *const c_char,
    seed: u64,
    epoch: u64,
    out_flat_indices: *mut u32,
    flat_cap: usize,
    out_flat_len: *mut usize,
    out_batch_offsets: *mut u32,
    offsets_cap: usize,
    out_num_batches: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let s = optional_cstr(sampler_cstr, "sampler_cstr")?.unwrap_or("sequential");
        let sk = match s.to_ascii_lowercase().as_str() {
            "sequential" => SamplerKind::Sequential,
            "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle { seed, epoch },
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown sampler '{other}' (expected sequential/philox_shuffle)"),
                ))
            }
        };
        let ds = Arc::new(VecDataset::new((0..dataset_len).collect::<Vec<usize>>()));
        let cfg = DataLoaderConfig {
            batch_size: batch_size.max(1),
            num_workers: num_workers.max(1),
            prefetch_factor: 2,
            drop_last,
            sampler: sk,
        };
        let loader = ParallelDataLoader::new(ds, |items| items, cfg);
        let mut flat = Vec::new();
        let mut offsets = vec![0u32];
        let mut num_batches = 0usize;
        for batch in loader.iter() {
            for idx in batch {
                flat.push(idx as u32);
            }
            offsets.push(flat.len() as u32);
            num_batches += 1;
        }
        if let Some(ofl) = NonNull::new(out_flat_len) {
            // SAFETY: `ofl` is non-null and writable per C API contract.
            unsafe {
                *ofl.as_ptr() = flat.len();
            }
        }
        if let Some(onb) = NonNull::new(out_num_batches) {
            // SAFETY: `onb` is non-null and writable per C API contract.
            unsafe {
                *onb.as_ptr() = num_batches;
            }
        }
        if out_flat_indices.is_null()
            && flat_cap == 0
            && out_batch_offsets.is_null()
            && offsets_cap == 0
        {
            if out_flat_len.is_null() && out_num_batches.is_null() {
                return Err((
                    SYNOP_ERR_NULL_POINTER,
                    "all output pointers are null in parallel_batch_indices".to_string(),
                ));
            }
            return Ok(());
        }
        let flat_dst = require_slice_mut(out_flat_indices, flat_cap, "out_flat_indices")?;
        if flat_cap < flat.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_flat_indices capacity {flat_cap} < required {}", flat.len()),
            ));
        }
        flat_dst[..flat.len()].copy_from_slice(&flat);
        if !out_batch_offsets.is_null() || offsets_cap > 0 {
            let off_dst = require_slice_mut(out_batch_offsets, offsets_cap, "out_batch_offsets")?;
            if offsets_cap < offsets.len() {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!(
                        "out_batch_offsets capacity {offsets_cap} < required {}",
                        offsets.len()
                    ),
                ));
            }
            off_dst[..offsets.len()].copy_from_slice(&offsets);
        }
        Ok(())
    })
}

// ============================================================================
// 5. Full 29/29 `synop-io` `pub use` Format Catalog & Type Witness
// ============================================================================

/// Live Layer 2 I/O format metadata & compile-time type-coverage witness anchoring all 29
/// `synop-io` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_io_format_catalog(out: *mut SynopIoFormatCatalog) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        fn _assert_io_dataset<D: synop_io::Dataset>() {}
        let _assert_ds: fn() = _assert_io_dataset::<VecDataset<f32>>;
        let _save_st: fn(
            String,
            &[(&str, &DenseTensor)],
            &synop_compute::ComputeContext,
        ) -> synop_io::IoResult<()> = synop_io::save_safetensors;
        let _ser_st: fn(
            &[(&str, &DenseTensor)],
            &synop_compute::ComputeContext,
        ) -> synop_io::IoResult<Vec<u8>> = synop_io::serialize_safetensors;
        let _witness: Option<(
            synop_io::IoResult<()>,
            synop_io::ParallelDataLoaderIter<Vec<f32>>,
            MapDataset<VecDataset<f32>, fn(usize, f32) -> f32, f32>,
        )> = None;
        *out_ref = SynopIoFormatCatalog {
            ggml_type_f32: GGML_TYPE_F32,
            ggml_type_f16: GGML_TYPE_F16,
            ggml_type_bf16: GGML_TYPE_BF16,
            ggml_type_q4_0: GGML_TYPE_Q4_0,
            ggml_type_q8_0: GGML_TYPE_Q8_0,
            ggml_type_q4_k: GGML_TYPE_Q4_K,
            ggml_type_q5_k: GGML_TYPE_Q5_K,
            ggml_type_q6_k: GGML_TYPE_Q6_K,
            ggml_type_iq2_xxs: GGML_TYPE_IQ2_XXS,
            gguf_tensor_info_bytes: core::mem::size_of::<GgufTensorInfo>() as u32,
            gguf_meta_value_bytes: core::mem::size_of::<GgufMetaValue>() as u32,
            dataloader_config_bytes: core::mem::size_of::<DataLoaderConfig>() as u32,
            sampler_kind_bytes: core::mem::size_of::<SamplerKind>() as u32,
            mmap_file_bytes: core::mem::size_of::<MmapFile>() as u32,
            pub_use_symbol_count: 29,
        };
        Ok(())
    })
}
