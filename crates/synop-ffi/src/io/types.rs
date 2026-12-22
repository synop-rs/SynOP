//! Shared helpers, C99 POD structs, and opaque handles for `io`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::collections::HashMap;
use synop_compute::DenseTensor;
use synop_io::{GgufFile, GgufMetaValue, GgufTensorInfo, GgufWriter, IoError, MmapFile};
use crate::firewall::{
    map_compute_err, require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE,
    SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER,
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn map_io_err(e: IoError) -> (SynopStatus, String) {
    match e {
        IoError::InvalidFormat(msg) => (SYNOP_ERR_INVALID_ARG, msg),
        IoError::Io(ioe) => (SYNOP_ERR_COMPUTE, ioe.to_string()),
        IoError::Compute(ce) => map_compute_err(ce),
    }
}

#[inline]
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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
pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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
pub(super) fn write_cstr_buf(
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
pub(super) fn write_bytes_buf(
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
    pub(super) map: HashMap<String, DenseTensor>,
    pub(super) sorted_keys: Vec<String>,
}

impl SynopSafetensorsBundleHandle {
    pub(super) fn into_raw(map: HashMap<String, DenseTensor>) -> *mut Self {
        let mut sorted_keys: Vec<String> = map.keys().cloned().collect();
        sorted_keys.sort();
        Box::into_raw(Box::new(Self { map, sorted_keys }))
    }
}

/// Opaque 8-byte C handle owning a `synop_io::GgufWriter`.
pub struct SynopGgufWriterHandle {
    pub(super) inner: GgufWriter,
}

impl SynopGgufWriterHandle {
    pub(super) fn into_raw(inner: GgufWriter) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}

/// Opaque 8-byte C handle owning a parsed GGUF v3 file and its backing byte buffer.
pub struct SynopGgufFileHandle {
    pub(super) version: u32,
    pub(super) data_section_offset: usize,
    _metadata: HashMap<String, GgufMetaValue>,
    pub(super) tensors: Vec<GgufTensorInfo>,
    pub(super) raw: Vec<u8>,
}

impl SynopGgufFileHandle {
    pub(super) fn from_raw(raw: Vec<u8>) -> FfiResult<*mut Self> {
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
    pub(super) inner: MmapFile,
}

impl SynopMmapFileHandle {
    pub(super) fn into_raw(inner: MmapFile) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }
}
