//! Pure C99 ABI (`extern "C"`) for SynOP (`libsynop_ffi.so` / `libsynop_ffi.a`).
//!
//! Carries SynOP's Rust safety invariants directly across the C99 / C++20 boundary:
//! - PanicFirewall (`catch_unwind` + `dlclose`-safe 1032B `Copy` TLS `ErrorSlot`)
//! - Physical NULL rejection (`NonNull` validation on every pointer parameter)
//! - Domain scalars (`PositiveF32`, `NonNegativeF32`, `UnitIntervalF32`, `LogProbF32`, `DeviceAddr`)
//! - Zero-sync 4B `DeviceNumericStatus` latch + `TypedTensor<Finite/MaskSafe>` purification
//! - Zero-extra-pass `VerifiedGrads::clip_and_verify` + Layer 6 universal RL smoke

#![deny(clippy::all)]
#![allow(
    clippy::not_unsafe_ptr_arg_deref,
    clippy::too_many_arguments,
    clippy::type_complexity,
    clippy::large_enum_variant,
    clippy::doc_lazy_continuation
)]

pub mod audio;
pub mod autograd;
pub mod compute;
pub mod diagnostics;
pub mod dist;
pub mod firewall;
pub mod foundation;
#[cfg(feature = "framework")]
pub mod framework;
pub mod graph;
pub mod hal;
pub mod inspect;
pub mod io;
pub mod model;
pub mod nn;
#[cfg(feature = "framework")]
pub mod rl;
#[cfg(feature = "framework")]
pub mod rl_trainers;
pub mod serve;
pub mod tensor;
pub mod three_d;
pub mod translate;
pub mod vision;

use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::{Arc, OnceLock};

use synop_compute::{
    add as rust_add, apply_additive_mask as rust_apply_additive_mask,
    log_softmax_mask_safe as rust_log_softmax_mask_safe, matmul as rust_matmul, mul as rust_mul,
    softmax as rust_softmax, softmax_mask_safe as rust_softmax_mask_safe, sub as rust_sub,
    ComputeContext, DenseTensor, Finite, MaskSafe, TypedTensor, Unverified,
};
use synop_dtype::{
    validate_slice_f32, validate_slice_f64, DomainScalarError, FiniteF32, FiniteF64, LogProbF32,
    NonNegativeF32, PositiveF32, UnitIntervalF32,
};
use synop_hal::DeviceAddr;
use synop_opschema::{CoreOpTableView, SCHEMA_ABI_VERSION};

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NON_FINITE,
    SYNOP_ERR_NULL_POINTER, SYNOP_ERR_OUT_OF_DOMAIN,
};

#[cfg(feature = "framework")]
use crate::firewall::SYNOP_ERR_RL;

static CPU_CTX: OnceLock<Arc<ComputeContext>> = OnceLock::new();

pub(crate) fn cpu_ctx() -> FfiResult<Arc<ComputeContext>> {
    if let Some(ctx) = CPU_CTX.get() {
        return Ok(Arc::clone(ctx));
    }
    let ctx = ComputeContext::cpu(1).map_err(map_compute_err)?;
    let _ = CPU_CTX.set(Arc::clone(&ctx));
    Ok(CPU_CTX.get().map(Arc::clone).unwrap_or(ctx))
}

fn map_domain_err(e: DomainScalarError) -> (SynopStatus, String) {
    match e {
        DomainScalarError::NonFinite(nf) => (SYNOP_ERR_NON_FINITE, format!("non-finite: {nf}")),
        DomainScalarError::OutOfDomain(msg) => (SYNOP_ERR_OUT_OF_DOMAIN, msg.to_string()),
    }
}

/// Opaque 8-byte C handle owning a Rust `DenseTensor`.
pub struct SynopTensorHandle {
    pub(crate) inner: DenseTensor,
}

impl SynopTensorHandle {
    pub(crate) fn into_raw(inner: DenseTensor) -> *mut Self {
        Box::into_raw(Box::new(Self { inner }))
    }

    pub(crate) fn as_dense(&self) -> &DenseTensor {
        &self.inner
    }

    pub(crate) fn as_dense_mut(&mut self) -> &mut DenseTensor {
        &mut self.inner
    }
}

/// C99 POD snapshot of the 4-byte `DeviceNumericStatus` latch (`12` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopNumericStatusInfo {
    pub raw_bits: u32,
    pub first_op_tag: u32,
    pub is_clean: u8,
    pub has_nan: u8,
    pub has_pos_inf: u8,
    pub has_neg_inf: u8,
}

/// C99 POD output of `synop_rl_grpo_loss` (`40` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopGrpoLossResult {
    pub total_loss: f64,
    pub policy_loss: f64,
    pub kl_loss: f64,
    pub clip_fraction: f64,
    pub approx_kl: f64,
}

// ============================================================================
// 1. Metadata & SSOT ABI Introspection
// ============================================================================

static VERSION_CSTR: OnceLock<std::ffi::CString> = OnceLock::new();

/// Returns the NUL-terminated UTF-8 SynOP crate version string.
#[no_mangle]
pub extern "C" fn synop_version_utf8() -> *const c_char {
    let cs = VERSION_CSTR.get_or_init(|| {
        std::ffi::CString::new(synop::version())
            .unwrap_or_else(|_| std::ffi::CString::new("0.0.1").unwrap_or_default())
    });
    cs.as_ptr()
}

/// Returns the `synop-opschema` SSOT ABI version (`0x00010300`).
#[no_mangle]
pub extern "C" fn synop_abi_version() -> u32 {
    SCHEMA_ABI_VERSION
}

/// Returns the live pinned core op count from `synop-opschema` `.rodata`.
#[no_mangle]
pub extern "C" fn synop_core_op_count() -> u32 {
    CoreOpTableView::pin_core_op_table().len() as u32
}

/// Returns the number of target hardware backends supported by SynOP.
#[no_mangle]
pub extern "C" fn synop_target_backends_count() -> usize {
    synop::target_backends().len()
}

/// Writes the UTF-8 backend name at `index` into `out_buf` (NUL-terminated) and writes byte length
/// (excluding NUL) to `out_len` if non-null.
#[no_mangle]
pub extern "C" fn synop_target_backend_at(
    index: usize,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let backends = synop::target_backends();
        let name = backends.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("backend index {index} out of range (len={})", backends.len()),
            )
        })?;
        let bytes = name.as_bytes();
        if let Some(olen) = NonNull::new(out_len) {
            // SAFETY: `olen` is non-null and writable per C API contract.
            unsafe {
                *olen.as_ptr() = bytes.len();
            }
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
    })
}

// ============================================================================
// 2. Step 1–3 Safety Primitives (Domain Scalars, DeviceAddr, NumericStatus)
// ============================================================================

/// Validates that every `f32` in `data[0..len]` is finite (`!NaN && !±Inf`).
/// On failure, writes the offending index to `out_bad_index` (if non-null) and returns `SYNOP_ERR_NON_FINITE`.
#[no_mangle]
pub extern "C" fn synop_validate_f32_slice(
    data: *const f32,
    len: usize,
    out_bad_index: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let slice = require_slice(data, len, "data")?;
        if let Err((idx, kind)) = validate_slice_f32(slice) {
            if let Some(ob) = NonNull::new(out_bad_index) {
                // SAFETY: `ob` is non-null and writable.
                unsafe {
                    *ob.as_ptr() = idx;
                }
            }
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite f32 at index {idx}: {kind}"),
            ));
        }
        Ok(())
    })
}

/// Validates that every `f64` in `data[0..len]` is finite (`!NaN && !±Inf`).
#[no_mangle]
pub extern "C" fn synop_validate_f64_slice(
    data: *const f64,
    len: usize,
    out_bad_index: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let slice = require_slice(data, len, "data")?;
        if let Err((idx, kind)) = validate_slice_f64(slice) {
            if let Some(ob) = NonNull::new(out_bad_index) {
                // SAFETY: `ob` is non-null and writable.
                unsafe {
                    *ob.as_ptr() = idx;
                }
            }
            return Err((
                SYNOP_ERR_NON_FINITE,
                format!("non-finite f64 at index {idx}: {kind}"),
            ));
        }
        Ok(())
    })
}

/// Validates `FiniteF32` (`v.is_finite()`).
#[no_mangle]
pub extern "C" fn synop_validate_finite_f32(v: f32, out_val: *mut f32) -> SynopStatus {
    ffi_guard(|| {
        let p = FiniteF32::try_new(v)
            .map_err(|nf| (SYNOP_ERR_NON_FINITE, format!("non-finite f32: {nf}")))?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable.
            unsafe {
                *out.as_ptr() = p.get();
            }
        }
        Ok(())
    })
}

/// Validates `FiniteF64` (`v.is_finite()`).
#[no_mangle]
pub extern "C" fn synop_validate_finite_f64(v: f64, out_val: *mut f64) -> SynopStatus {
    ffi_guard(|| {
        let p = FiniteF64::try_new(v)
            .map_err(|nf| (SYNOP_ERR_NON_FINITE, format!("non-finite f64: {nf}")))?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable.
            unsafe {
                *out.as_ptr() = p.get();
            }
        }
        Ok(())
    })
}

/// Validates `PositiveF32` (`v > 0.0 && v.is_finite()`).
#[no_mangle]
pub extern "C" fn synop_validate_positive_f32(v: f32, out_val: *mut f32) -> SynopStatus {
    ffi_guard(|| {
        let p = PositiveF32::try_new(v).map_err(map_domain_err)?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable.
            unsafe {
                *out.as_ptr() = p.get();
            }
        }
        Ok(())
    })
}

/// Validates `NonNegativeF32` (`v >= 0.0 && v.is_finite()`).
#[no_mangle]
pub extern "C" fn synop_validate_non_negative_f32(v: f32, out_val: *mut f32) -> SynopStatus {
    ffi_guard(|| {
        let p = NonNegativeF32::try_new(v).map_err(map_domain_err)?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable.
            unsafe {
                *out.as_ptr() = p.get();
            }
        }
        Ok(())
    })
}

/// Validates `UnitIntervalF32` (`0.0 <= v <= 1.0`).
#[no_mangle]
pub extern "C" fn synop_validate_unit_interval_f32(v: f32, out_val: *mut f32) -> SynopStatus {
    ffi_guard(|| {
        let p = UnitIntervalF32::try_new(v).map_err(map_domain_err)?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable.
            unsafe {
                *out.as_ptr() = p.get();
            }
        }
        Ok(())
    })
}

/// Validates `LogProbF32` (`v <= 0.0 && v.is_finite()`).
#[no_mangle]
pub extern "C" fn synop_validate_log_prob_f32(v: f32, out_val: *mut f32) -> SynopStatus {
    ffi_guard(|| {
        let p = LogProbF32::try_new(v).map_err(map_domain_err)?;
        if let Some(out) = NonNull::new(out_val) {
            // SAFETY: `out` is non-null and writable.
            unsafe {
                *out.as_ptr() = p.get();
            }
        }
        Ok(())
    })
}

/// Returns `true` iff `addr != 0` (`synop_hal::DeviceAddr::new(addr).is_some()`).
#[no_mangle]
pub extern "C" fn synop_is_valid_device_addr(addr: u64) -> bool {
    DeviceAddr::new(addr).is_some()
}

/// Reads the live 4-byte `DeviceNumericStatus` latch on the shared CPU compute context.
#[no_mangle]
pub extern "C" fn synop_numeric_status_snapshot(out: *mut SynopNumericStatusInfo) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let ctx = cpu_ctx()?;
        let s = ctx.numeric_status().snapshot();
        *out_ref = SynopNumericStatusInfo {
            raw_bits: s.raw_bits,
            first_op_tag: s.first_op_tag,
            is_clean: u8::from(s.is_clean()),
            has_nan: u8::from(s.has_nan),
            has_pos_inf: u8::from(s.has_pos_inf),
            has_neg_inf: u8::from(s.has_neg_inf),
        };
        Ok(())
    })
}

/// Clears the 4-byte `DeviceNumericStatus` latch on the shared CPU compute context.
#[no_mangle]
pub extern "C" fn synop_numeric_status_clear() -> SynopStatus {
    ffi_guard(|| {
        let ctx = cpu_ctx()?;
        ctx.numeric_status().clear();
        Ok(())
    })
}

// ============================================================================
// 3. Opaque 8B RAII `SynopTensorHandle` Lifecycle & Core Ops
// ============================================================================

/// Creates an F32 tensor from raw host data without rejecting `-Inf` (unverified ingress).
#[no_mangle]
pub extern "C" fn synop_tensor_from_f32(
    data: *const f32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = DenseTensor::from_f32_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Creates a proven-`Finite` F32 tensor (`TypedTensor<Finite>`), rejecting `NaN` and `±Inf`.
#[no_mangle]
pub extern "C" fn synop_tensor_from_f32_finite(
    data: *const f32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = TypedTensor::<Finite>::from_f32_slice(&ctx, dims_s, data_s)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t.into_dense());
        Ok(())
    })
}

/// Creates a proven-`MaskSafe` F32 tensor (`TypedTensor<MaskSafe>`): rejects `NaN` & `+Inf`, permits `-Inf`.
#[no_mangle]
pub extern "C" fn synop_tensor_from_f32_mask_safe(
    data: *const f32,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = TypedTensor::<MaskSafe>::from_f32_slice(&ctx, dims_s, data_s)
            .map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t.into_dense());
        Ok(())
    })
}

/// Creates a causal upper-triangular `-Inf` / `0.0` attention mask `[seq_len, seq_len]`.
#[no_mangle]
pub extern "C" fn synop_tensor_causal_mask_f32(
    seq_len: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let m = TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq_len).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(m.into_dense());
        Ok(())
    })
}

/// Creates a zero-initialized F32 tensor.
#[no_mangle]
pub extern "C" fn synop_tensor_zeros_f32(
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = DenseTensor::zeros_f32(&ctx, dims_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Creates a ones-initialized F32 tensor.
#[no_mangle]
pub extern "C" fn synop_tensor_ones_f32(
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let numel: usize = dims_s
            .iter()
            .try_fold(1usize, |acc, &d| {
                if d < 0 {
                    None
                } else {
                    acc.checked_mul(d as usize)
                }
            })
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid shape for ones".to_string()))?;
        let ctx = cpu_ctx()?;
        let ones = vec![1.0f32; numel];
        let t = DenseTensor::from_f32_slice(&ctx, dims_s, &ones).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Clones a tensor handle (shared storage clone).
#[no_mangle]
pub extern "C" fn synop_tensor_clone(
    handle: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = SynopTensorHandle::into_raw(h.inner.clone());
        Ok(())
    })
}

/// Frees a `SynopTensorHandle` allocated by `synop_tensor_*` (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_tensor_free(handle: *mut SynopTensorHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was created by `Box::into_raw` in `SynopTensorHandle::into_raw` and is freed at most once.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Frees a heap-allocated NUL-terminated UTF-8 string returned by `synop_*` C99 APIs
/// (NULL-safe no-op, like C `free`).
#[no_mangle]
pub extern "C" fn synop_string_free(ptr: *mut c_char) {
    if let Some(nn) = NonNull::new(ptr) {
        // SAFETY: `nn` was created by `std::ffi::CString::into_raw` in `libsynop_ffi` and is freed at most once.
        unsafe {
            drop(std::ffi::CString::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the rank of a tensor.
#[no_mangle]
pub extern "C" fn synop_tensor_rank(
    handle: *const SynopTensorHandle,
    out_rank: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_rank, "out_rank")?;
        *out = h.inner.rank();
        Ok(())
    })
}

/// Queries the total element count of a tensor.
#[no_mangle]
pub extern "C" fn synop_tensor_numel(
    handle: *const SynopTensorHandle,
    out_numel: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_numel, "out_numel")?;
        *out = h.inner.numel();
        Ok(())
    })
}

/// Copies the tensor's shape into `out_dims[0..cap]` and writes `rank` into `out_rank` (if non-null).
#[no_mangle]
pub extern "C" fn synop_tensor_shape(
    handle: *const SynopTensorHandle,
    out_dims: *mut i64,
    cap: usize,
    out_rank: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let rank = h.inner.rank();
        if let Some(or) = NonNull::new(out_rank) {
            // SAFETY: `or` is non-null and writable.
            unsafe {
                *or.as_ptr() = rank;
            }
        }
        let dst = require_slice_mut(out_dims, cap, "out_dims")?;
        if cap < rank {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_dims capacity {cap} < rank {rank}"),
            ));
        }
        let dims = h.inner.dims();
        for i in 0..rank {
            dst[i] = dims[i] as i64;
        }
        Ok(())
    })
}

/// Creates an F64 tensor from raw host data.
#[no_mangle]
pub extern "C" fn synop_tensor_from_f64(
    data: *const f64,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = DenseTensor::from_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Creates an I64 tensor from raw host data.
#[no_mangle]
pub extern "C" fn synop_tensor_from_i64(
    data: *const i64,
    data_len: usize,
    dims: *const i64,
    rank: usize,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let data_s = require_slice(data, data_len, "data")?;
        let dims_s = require_slice(dims, rank, "dims")?;
        let ctx = cpu_ctx()?;
        let t = DenseTensor::from_slice(&ctx, dims_s, data_s).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(t);
        Ok(())
    })
}

/// Copies F64 tensor contents into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_tensor_copy_f64(
    handle: *const SynopTensorHandle,
    out_data: *mut f64,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let vec = h.inner.to_vec::<f64>(&ctx).map_err(map_compute_err)?;
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vec.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {}", vec.len()),
            ));
        }
        dst[..vec.len()].copy_from_slice(&vec);
        Ok(())
    })
}

/// Copies I64 tensor contents into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_tensor_copy_i64(
    handle: *const SynopTensorHandle,
    out_data: *mut i64,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let vec = h.inner.to_vec::<i64>(&ctx).map_err(map_compute_err)?;
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vec.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {}", vec.len()),
            ));
        }
        dst[..vec.len()].copy_from_slice(&vec);
        Ok(())
    })
}

/// Writes the tensor's C99 `SynopDTypeTag` (`ScalarDType::abi_tag().0`).
#[no_mangle]
pub extern "C" fn synop_tensor_dtype_tag(
    handle: *const SynopTensorHandle,
    out_dtype_tag: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_dtype_tag, "out_dtype_tag")?;
        *out = h.inner.dtype().abi_tag().0;
        Ok(())
    })
}

/// Copies F32 tensor contents into `out_data[0..cap]`.
#[no_mangle]
pub extern "C" fn synop_tensor_copy_f32(
    handle: *const SynopTensorHandle,
    out_data: *mut f32,
    cap: usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let vec = h.inner.to_f32_vec(&ctx).map_err(map_compute_err)?;
        let dst = require_slice_mut(out_data, cap, "out_data")?;
        if cap < vec.len() {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                format!("out_data capacity {cap} < numel {}", vec.len()),
            ));
        }
        dst[..vec.len()].copy_from_slice(&vec);
        Ok(())
    })
}

/// Asserts that every element of `handle` is strictly finite (`!NaN && !±Inf`).
#[no_mangle]
pub extern "C" fn synop_tensor_assert_finite(handle: *const SynopTensorHandle) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        h.inner
            .assert_finite_if_strict(&ctx, "synop_tensor_assert_finite")
            .map_err(map_compute_err)
    })
}

/// Asserts that `handle` is `MaskSafe` (`!NaN && !+Inf`; `-Inf` permitted).
#[no_mangle]
pub extern "C" fn synop_tensor_assert_mask_safe(handle: *const SynopTensorHandle) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ctx = cpu_ctx()?;
        let _ = TypedTensor::<Unverified>::from_raw(h.inner.clone())
            .verify_mask_safe(&ctx, "synop_tensor_assert_mask_safe")
            .map_err(map_compute_err)?;
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tensor_add(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_add(&ctx, &ha.inner, &hb.inner).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tensor_add_finite(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let fa = TypedTensor::<Unverified>::from_raw(ha.inner.clone())
            .verify_finite(&ctx, "synop_tensor_add_finite(a)")
            .map_err(map_compute_err)?;
        let fb = TypedTensor::<Unverified>::from_raw(hb.inner.clone())
            .verify_finite(&ctx, "synop_tensor_add_finite(b)")
            .map_err(map_compute_err)?;
        let out = synop_compute::add_finite(&ctx, &fa, &fb).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tensor_sub(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_sub(&ctx, &ha.inner, &hb.inner).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tensor_mul(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_mul(&ctx, &ha.inner, &hb.inner).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tensor_matmul(
    a: *const SynopTensorHandle,
    b: *const SynopTensorHandle,
    transpose_b: bool,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let ha = require_non_null(a, "a")?;
        let hb = require_non_null(b, "b")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_matmul(&ctx, &ha.inner, &hb.inner, transpose_b).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

#[no_mangle]
pub extern "C" fn synop_tensor_softmax(
    x: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hx = require_non_null(x, "x")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let out = rust_softmax(&ctx, &hx.inner).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Purifying `MaskSafe -> Finite` softmax across the C99 boundary.
#[no_mangle]
pub extern "C" fn synop_tensor_softmax_mask_safe(
    logits: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ms = TypedTensor::<Unverified>::from_raw(hl.inner.clone())
            .verify_mask_safe(&ctx, "synop_tensor_softmax_mask_safe")
            .map_err(map_compute_err)?;
        let out = rust_softmax_mask_safe(&ctx, &ms).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

/// Applies an additive `MaskSafe` mask to `Finite` scores, producing `MaskSafe` masked scores.
#[no_mangle]
pub extern "C" fn synop_tensor_apply_additive_mask(
    scores: *const SynopTensorHandle,
    mask: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hs = require_non_null(scores, "scores")?;
        let hm = require_non_null(mask, "mask")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let s_fin = TypedTensor::<Unverified>::from_raw(hs.inner.clone())
            .verify_finite(&ctx, "synop_tensor_apply_additive_mask.scores")
            .map_err(map_compute_err)?;
        let m_safe = TypedTensor::<Unverified>::from_raw(hm.inner.clone())
            .verify_mask_safe(&ctx, "synop_tensor_apply_additive_mask.mask")
            .map_err(map_compute_err)?;
        let out = rust_apply_additive_mask(&ctx, &s_fin, &m_safe).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

/// Purifying `MaskSafe -> Finite` log-softmax across the C99 boundary.
#[no_mangle]
pub extern "C" fn synop_tensor_log_softmax_mask_safe(
    logits: *const SynopTensorHandle,
    out_handle: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let hl = require_non_null(logits, "logits")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let ctx = cpu_ctx()?;
        let ms = TypedTensor::<Unverified>::from_raw(hl.inner.clone())
            .verify_mask_safe(&ctx, "synop_tensor_log_softmax_mask_safe")
            .map_err(map_compute_err)?;
        let out = rust_log_softmax_mask_safe(&ctx, &ms).map_err(map_compute_err)?;
        *out_slot = SynopTensorHandle::into_raw(out.into_dense());
        Ok(())
    })
}

// ============================================================================
// 4. Zero-Extra-Pass Verified Gradients (`VerifiedGrads::clip_and_verify`)
// ============================================================================

/// Fused single-pass finite verification + optional L2 clipping over `grads[0..count]`.
#[no_mangle]
pub extern "C" fn synop_clip_and_verify_grads(
    grads: *const *mut SynopTensorHandle,
    count: usize,
    max_norm: f32,
    out_total_norm: *mut f32,
) -> SynopStatus {
    ffi_guard(|| {
        let ptrs = require_slice(grads, count, "grads")?;
        let max_pos = PositiveF32::try_new(max_norm).map_err(map_domain_err)?;
        let ctx = cpu_ctx()?;
        let mut nns = Vec::with_capacity(count);
        let mut owned = Vec::with_capacity(count);
        for (i, &p) in ptrs.iter().enumerate() {
            let nn = NonNull::new(p).ok_or_else(|| {
                (
                    SYNOP_ERR_NULL_POINTER,
                    format!("null gradient handle at index {i}"),
                )
            })?;
            // SAFETY: each element in `ptrs` is a live `SynopTensorHandle` validated non-null above.
            owned.push(unsafe { nn.as_ref().inner.clone() });
            nns.push(nn);
        }
        let verified = synop_math::VerifiedGrads::clip_and_verify(&ctx, &mut owned, max_pos)
            .map_err(map_compute_err)?;
        let norm = verified.total_norm().get();
        // Write back the clipped (possibly CoW-cloned) tensors into caller handles.
        for (mut nn, clipped) in nns.into_iter().zip(owned) {
            // SAFETY: each `nn` was validated non-null and is exclusively mutated after verification succeeds.
            unsafe {
                nn.as_mut().inner = clipped;
            }
        }
        if let Some(on) = NonNull::new(out_total_norm) {
            // SAFETY: `on` is non-null and writable.
            unsafe {
                *on.as_ptr() = norm;
            }
        }
        Ok(())
    })
}

// ============================================================================
// 5. Layer 6 Universal RL Smoke (`#[cfg(feature = "framework")]`)
// ============================================================================

#[cfg(feature = "framework")]
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_rl_grpo_loss(
    policy_log_probs: *const f32,
    old_log_probs: *const f32,
    ref_log_probs: *const f32,
    advantages: *const f32,
    len: usize,
    clip_low: f64,
    clip_high: f64,
    kl_beta: f64,
    out: *mut SynopGrpoLossResult,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out, "out")?;
        let pol = require_slice(policy_log_probs, len, "policy_log_probs")?;
        let old = require_slice(old_log_probs, len, "old_log_probs")?;
        let ref_slice = if ref_log_probs.is_null() {
            None
        } else {
            Some(require_slice(ref_log_probs, len, "ref_log_probs")?)
        };
        let adv = require_slice(advantages, len, "advantages")?;
        let res = synop_framework::rl::grpo_loss(
            pol,
            old,
            ref_slice,
            adv,
            clip_low,
            clip_high,
            kl_beta,
            synop_framework::rl::KlEstimator::K3,
        )
        .map_err(|e| (SYNOP_ERR_RL, format!("{e}")))?;
        *out_ref = SynopGrpoLossResult {
            total_loss: res.total_loss,
            policy_loss: res.policy_loss,
            kl_loss: res.kl_loss,
            clip_fraction: res.clip_fraction,
            approx_kl: res.approx_kl,
        };
        Ok(())
    })
}

#[cfg(feature = "framework")]
#[no_mangle]
pub extern "C" fn synop_rl_opd_divergence_loss(
    student_log_probs: *const f32,
    teacher_log_probs: *const f32,
    len: usize,
    mode: u32,
    out_loss: *mut f64,
) -> SynopStatus {
    ffi_guard(|| {
        let out_ref = require_non_null_mut(out_loss, "out_loss")?;
        let s = require_slice(student_log_probs, len, "student_log_probs")?;
        let t = require_slice(teacher_log_probs, len, "teacher_log_probs")?;
        let div_mode = match mode {
            0 => synop_framework::distill::OpdDivergenceKind::ReverseKl,
            1 => synop_framework::distill::OpdDivergenceKind::ForwardKl,
            2 => synop_framework::distill::OpdDivergenceKind::GeneralizedJsd { beta: 0.5 },
            _ => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown OPD mode {mode} (expected 0=ReverseKl, 1=ForwardKl, 2=JSD)"),
                ))
            }
        };
        let out = synop_framework::distill::opd_divergence_loss(s, t, None, div_mode)
            .map_err(|e| (SYNOP_ERR_RL, format!("{e}")))?;
        *out_ref = out.loss;
        Ok(())
    })
}

/// Sets the runtime active CPU worker thread limit (`1..=pool_max`).
#[no_mangle]
pub extern "C" fn synop_set_num_threads(num_threads: u32) {
    synop_compute::set_num_threads(num_threads as usize);
}

/// Returns the current runtime active CPU worker thread limit.
#[no_mangle]
pub extern "C" fn synop_get_num_threads() -> u32 {
    synop_compute::get_num_threads() as u32
}
