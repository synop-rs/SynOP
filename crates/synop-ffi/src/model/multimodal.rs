use core::ffi::c_char;
use core::ptr::NonNull;
use std::sync::Arc;

use synop_dtype::StorageFormat;
use synop_model::{
    ActionSafetyBounds, Blake2b256, DenseF32ModalityCodec, EncoderProjectorBridge,
    ModalityCodecRegistry, ModalityHash, ModalityInputCodec, ModalityPayload, ModalitySpanHeader,
};

use crate::{
    SynopTensorHandle, cpu_ctx,
};
use crate::firewall::{
    SYNOP_ERR_NON_FINITE, SynopStatus, ffi_guard, require_non_null, require_non_null_mut,
    require_slice, require_slice_mut,
};
use crate::foundation::parse_dtype;

use super::types::{
    SynopModelActionSafetyBoundsHandle, SynopModelEncoderProjectorBridgeInfo,
    SynopModelModalityCodecRegistryHandle, SynopModelModalityPayloadHandle,
    SynopModelModalitySpanHeaderInfo, copy_str_buf, map_model_err, optional_cstr,
    parse_modality_kind, parse_net_role, require_cstr, write_cstr_buf,
};

// ============================================================================
// 6. Multimodal Routing, BLAKE2b-256, Safety Bounds & Bridges
// ============================================================================

/// Returns whether a `ModalityKind` requires GATE-07 FP32 spatial coordinates.
#[no_mangle]
pub extern "C" fn synop_model_modality_requires_fp32_coords(
    kind_cstr: *const c_char,
    out_required: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let kind = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let out = require_non_null_mut(out_required, "out_required")?;
        *out = kind.requires_fp32_coords();
        Ok(())
    })
}

/// Computes the 32-byte RFC 7693 BLAKE2b-256 `ModalityHash` for a payload buffer.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_modality_hash(
    kind_cstr: *const c_char,
    codec_id: u32,
    shape: *const i64,
    rank: usize,
    dtype_cstr: *const c_char,
    raw_bytes: *const u8,
    raw_len: usize,
    out_digest_32: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let shape_s = require_slice(shape, rank, "shape")?;
        let dt = parse_dtype(require_cstr(dtype_cstr, "dtype_cstr")?)?;
        let raw = require_slice(raw_bytes, raw_len, "raw_bytes")?;
        let dst = require_slice_mut(out_digest_32, 32, "out_digest_32")?;
        let h = ModalityHash::from_payload_bytes(
            mk,
            codec_id,
            shape_s,
            StorageFormat::Dense(dt),
            raw,
        );
        dst.copy_from_slice(&h.digest);
        Ok(())
    })
}

/// Computes a 32-byte RFC 7693 BLAKE2b-256 digest with optional 16-byte personalization.
#[no_mangle]
pub extern "C" fn synop_model_blake2b_256(
    data: *const u8,
    len: usize,
    personalization_16: *const u8,
    out_digest_32: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let slice = require_slice(data, len, "data")?;
        let dst = require_slice_mut(out_digest_32, 32, "out_digest_32")?;
        let mut h = if personalization_16.is_null() {
            Blake2b256::new()
        } else {
            let p = require_slice(personalization_16, 16, "personalization_16")?;
            let mut arr = [0u8; 16];
            arr.copy_from_slice(p);
            Blake2b256::with_personalization(Some(&arr))
        };
        h.update(slice);
        dst.copy_from_slice(&h.finalize());
        Ok(())
    })
}

/// Constructs `ActionSafetyBounds` for Physical AI / VLA action clamping.
#[no_mangle]
pub extern "C" fn synop_model_action_safety_bounds_new(
    lower: *const f32,
    upper: *const f32,
    len: usize,
    has_max_abs_delta: bool,
    max_abs_delta: f32,
    out_handle: *mut *mut SynopModelActionSafetyBoundsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let lo = require_slice(lower, len, "lower")?;
        let hi = require_slice(upper, len, "upper")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let delta = if has_max_abs_delta {
            if !max_abs_delta.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    "max_abs_delta must be finite".to_string(),
                ));
            }
            Some(max_abs_delta)
        } else {
            None
        };
        let inner =
            ActionSafetyBounds::new(lo.to_vec(), hi.to_vec(), delta).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelActionSafetyBoundsHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelActionSafetyBoundsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_action_safety_bounds_free(
    handle: *mut SynopModelActionSafetyBoundsHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_action_safety_bounds_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Clamps an action chunk tensor against `ActionSafetyBounds` and optional previous action vector.
#[no_mangle]
pub extern "C" fn synop_model_action_safety_bounds_clamp(
    handle: *const SynopModelActionSafetyBoundsHandle,
    chunk: *const SynopTensorHandle,
    prev_action: *const f32,
    prev_action_len: usize,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(chunk, "chunk")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let pa = if prev_action.is_null() && prev_action_len == 0 {
            None
        } else {
            Some(require_slice(prev_action, prev_action_len, "prev_action")?)
        };
        let out = h
            .inner
            .clamp_action_chunk(&ctx, hc.as_dense(), pa)
            .map_err(map_model_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Constructs a `ModalityPayload` for `kind_cstr` and `primary` tensor.
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_new(
    kind_cstr: *const c_char,
    primary: *const SynopTensorHandle,
    out_handle: *mut *mut SynopModelModalityPayloadHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let hp = require_non_null(primary, "primary")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = ModalityPayload::new(mk, hp.as_dense().clone()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelModalityPayloadHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelModalityPayloadHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_free(handle: *mut SynopModelModalityPayloadHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_modality_payload_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Validates a `ModalityPayload` (including GATE-07 FP32 coordinate enforcement).
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_validate(
    handle: *const SynopModelModalityPayloadHandle,
    out_ok: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ok, "out_ok")?;
        h.inner.validate().map_err(map_model_err)?;
        *out = true;
        Ok(())
    })
}

/// Writes the debug name of a `ModalityPayload`'s `ModalityKind` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_kind(
    handle: *const SynopModelModalityPayloadHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&format!("{:?}", h.inner.kind), out_buf, cap, out_len)
    })
}

/// Creates a new empty `ModalityCodecRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_new(
    out_handle: *mut *mut SynopModelModalityCodecRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopModelModalityCodecRegistryHandle {
            inner: ModalityCodecRegistry::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelModalityCodecRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_free(
    handle: *mut SynopModelModalityCodecRegistryHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_modality_codec_registry_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Registers a `DenseF32ModalityCodec` input codec in `ModalityCodecRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_register_dense_f32_input(
    handle: *const SynopModelModalityCodecRegistryHandle,
    id: u32,
    kind_cstr: *const c_char,
    feature_dim: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let codec: Arc<dyn ModalityInputCodec> =
            Arc::new(DenseF32ModalityCodec::new(id, mk, feature_dim as usize));
        h.inner.register_input(codec).map_err(map_model_err)
    })
}

/// Checks whether an input codec is registered for `kind_cstr`.
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_has_input_codec(
    handle: *const SynopModelModalityCodecRegistryHandle,
    kind_cstr: *const c_char,
    out_has: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let out = require_non_null_mut(out_has, "out_has")?;
        *out = h.inner.input_codec(mk).is_ok();
        Ok(())
    })
}

/// Constructs a `ModalitySpanHeader` and populates `SynopModelModalitySpanHeaderInfo`.
#[no_mangle]
pub extern "C" fn synop_model_modality_span_header_init(
    token_offset: u32,
    token_len: u32,
    encoder_role_cstr: *const c_char,
    kind_cstr: *const c_char,
    flags: u8,
    out_info: *mut SynopModelModalitySpanHeaderInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let role = parse_net_role(
            optional_cstr(encoder_role_cstr, "encoder_role_cstr")?.unwrap_or("vision_encoder"),
        )?;
        let kind = parse_modality_kind(optional_cstr(kind_cstr, "kind_cstr")?.unwrap_or("vision"))?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let hdr = ModalitySpanHeader {
            mm_hash: ModalityHash::NONE,
            token_offset,
            token_len,
            encoder_role: role,
            kind,
            flags,
            custom_modality_id: 0,
            _pad: [0; 2],
        };
        *out = SynopModelModalitySpanHeaderInfo {
            mm_hash: hdr.mm_hash.digest,
            token_offset: hdr.token_offset,
            token_len: hdr.token_len,
            custom_modality_id: u32::from(hdr.custom_modality_id),
            flags: hdr.flags,
            _pad0: [0u8; 3],
            encoder_role: copy_str_buf::<32>(&hdr.encoder_role.to_string()),
            kind: copy_str_buf::<32>(&format!("{:?}", hdr.kind)),
        };
        Ok(())
    })
}

/// Constructs an `EncoderProjectorBridge` and populates `SynopModelEncoderProjectorBridgeInfo`.
#[no_mangle]
pub extern "C" fn synop_model_encoder_projector_bridge_init(
    kind_cstr: *const c_char,
    encoder_role_cstr: *const c_char,
    target_role_cstr: *const c_char,
    output_dim: u32,
    projector_role_cstr: *const c_char,
    requires_fp32_coords: bool,
    out_info: *mut SynopModelEncoderProjectorBridgeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let kind = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let encoder_role = parse_net_role(require_cstr(encoder_role_cstr, "encoder_role_cstr")?)?;
        let target_role = parse_net_role(require_cstr(target_role_cstr, "target_role_cstr")?)?;
        let projector_role = optional_cstr(projector_role_cstr, "projector_role_cstr")?
            .map(parse_net_role)
            .transpose()?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let bridge = EncoderProjectorBridge {
            kind,
            custom_modality_id: 0,
            encoder_role,
            projector_role,
            target_role,
            output_dim,
            requires_state_slot: None,
            requires_fp32_coords,
        };
        let proj_str = bridge
            .projector_role
            .map(|r| r.to_string())
            .unwrap_or_default();
        *out = SynopModelEncoderProjectorBridgeInfo {
            output_dim: bridge.output_dim,
            custom_modality_id: u32::from(bridge.custom_modality_id),
            has_projector_role: u8::from(bridge.projector_role.is_some()),
            requires_fp32_coords: u8::from(bridge.requires_fp32_coords),
            _pad0: [0u8; 6],
            kind: copy_str_buf::<32>(&format!("{:?}", bridge.kind)),
            encoder_role: copy_str_buf::<32>(&bridge.encoder_role.to_string()),
            projector_role: copy_str_buf::<32>(&proj_str),
            target_role: copy_str_buf::<32>(&bridge.target_role.to_string()),
        };
        Ok(())
    })
}
