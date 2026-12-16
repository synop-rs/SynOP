//! Open OOT Custom Quantization Registry (`StorageFormat::CustomQuant(CustomQuantId)`).
//!
//! Mirrors `DeviceKind::OOT_BASE` and `OpCode::OOT_BASE` so external quantization formats
//! (e.g., QuIP#, AQLM, NVFP6, custom 3-bit / ternary schemes) can register their
//! [`QuantCodecPair`] + [`QuantBlockSpec`] at runtime without editing `synop-dtype` core!
//!
//! Strictly `#![forbid(unsafe_code)]`; gated under `#[cfg(any(test, feature = "std"))]` so
//! `synop-dtype --no-default-features` remains 100% `#![no_std]` with zero `alloc`.

#[cfg(any(test, feature = "std"))]
use std::collections::HashMap;
#[cfg(any(test, feature = "std"))]
use std::sync::{Arc, OnceLock, RwLock};
#[cfg(any(test, feature = "std"))]
use std::vec;

#[cfg(any(test, feature = "std"))]
use crate::format::{CustomQuantId, DTypeFormatError};
#[cfg(any(test, feature = "std"))]
use crate::quant::spec::QuantBlockSpec;
#[cfg(any(test, feature = "std"))]
use crate::quant::weight_only::{QuantCodecError, QuantCodecPair};

/// Registered OOT custom quantization codec entry.
#[cfg(any(test, feature = "std"))]
#[derive(Clone)]
pub struct CustomQuantEntry {
    pub id: CustomQuantId,
    pub name: &'static str,
    pub spec: QuantBlockSpec,
    pub codec: Arc<dyn QuantCodecPair>,
}

/// Global thread-safe registry for OOT custom quantization codecs (`CustomQuantId::OOT_BASE..=0xFFFF`).
#[cfg(any(test, feature = "std"))]
pub struct CustomQuantRegistry;

#[cfg(any(test, feature = "std"))]
impl CustomQuantRegistry {
    fn table() -> &'static RwLock<HashMap<CustomQuantId, CustomQuantEntry>> {
        static TABLE: OnceLock<RwLock<HashMap<CustomQuantId, CustomQuantEntry>>> = OnceLock::new();
        TABLE.get_or_init(|| RwLock::new(HashMap::new()))
    }

    /// Registers an OOT custom quantization codec under `id` (`id.is_oot()` must be true).
    pub fn register(
        id: CustomQuantId,
        name: &'static str,
        spec: QuantBlockSpec,
        codec: Arc<dyn QuantCodecPair>,
    ) -> Result<(), DTypeFormatError> {
        if !id.is_oot() {
            return Err(DTypeFormatError::InvalidCustomQuantId(id.raw()));
        }
        Self::table().write().unwrap_or_else(|e| e.into_inner()).insert(
            id,
            CustomQuantEntry {
                id,
                name,
                spec,
                codec,
            },
        );
        Ok(())
    }

    /// Looks up a previously registered custom quantization codec.
    pub fn lookup(id: CustomQuantId) -> Option<CustomQuantEntry> {
        Self::table().read().unwrap_or_else(|e| e.into_inner()).get(&id).cloned()
    }

    /// Looks up a registered custom quantization codec by canonical name.
    pub fn lookup_by_name(name: &str) -> Option<CustomQuantEntry> {
        Self::table()
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .values()
            .find(|e| e.name == name)
            .cloned()
    }

    /// Computes exact physical data byte size for `numel` elements under a registered `CustomQuantId`.
    pub fn checked_byte_size(id: CustomQuantId, numel: u64) -> Result<u64, DTypeFormatError> {
        let entry = Self::lookup(id).ok_or(DTypeFormatError::UnregisteredCustomQuant(id.raw()))?;
        let blk = entry.codec.block_elements().max(1) as u64;
        if numel % blk != 0 {
            return Err(DTypeFormatError::UnalignedSubByteCount {
                numel,
                align_elems: blk,
            });
        }
        let blocks = numel / blk;
        blocks
            .checked_mul(entry.codec.block_bytes() as u64)
            .ok_or(DTypeFormatError::ByteSizeOverflow { numel })
    }

    /// Decodes a custom-quantized row buffer to `f32` via its registered [`QuantCodecPair`].
    pub fn decode_to_f32(
        id: CustomQuantId,
        src_data: &[u8],
        src_scales: &[f32],
        dst: &mut [f32],
    ) -> Result<(), QuantCodecError> {
        let entry = Self::lookup(id).ok_or(QuantCodecError::UnregisteredCustomQuant(id.raw()))?;
        entry.codec.decode_to_f32(src_data, src_scales, dst)
    }

    /// Generic FP32 dot product against a custom-quantized row using its registered codec.
    pub fn dot_f32(
        id: CustomQuantId,
        x_f32: &[f32],
        q_data: &[u8],
        q_scales: &[f32],
    ) -> Result<f32, QuantCodecError> {
        let entry = Self::lookup(id).ok_or(QuantCodecError::UnregisteredCustomQuant(id.raw()))?;
        let mut decoded = vec![0.0f32; x_f32.len()];
        entry.codec.decode_to_f32(q_data, q_scales, &mut decoded)?;
        let mut acc = 0.0f64;
        for (&a, &b) in x_f32.iter().zip(decoded.iter()) {
            acc += (a as f64) * (b as f64);
        }
        Ok(acc as f32)
    }
}
