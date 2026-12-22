use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::StorageFormat;
use synop_hal::pal::PathNormalizer;

use crate::blake2b::Blake2b256;
use crate::topology::{ModelError, ModelResult, NetRegistry, ParamPathId};

// ============================================================================
// Gate 0 DIP #1: ParamOverlayResolver (0 _parameters mutation)
// ============================================================================

/// Dyn-compatible parameter overlay resolver implemented by [`WeightBank`] (base) and
/// [`crate::adapter::AdapterBank`] (base + active LoRA/DoRA/Steering + orthogonal transforms).
pub trait ParamOverlayResolver: Send + Sync {
    fn resolve_param(
        &self,
        ctx: &ComputeContext,
        id: ParamPathId,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor>;

    fn has_overlay(&self, id: ParamPathId) -> bool;

    fn overlay_epoch(&self) -> u64;

    /// `None` for pure base weights, `Some(adapter_id.as_overlay_tag())` when an adapter is active.
    fn active_adapter_tag(&self) -> Option<u64>;
}

const _: Option<&dyn ParamOverlayResolver> = None;

// ============================================================================
// 48B WeightShardEntry & ZIP-Slip Guarded ShardedWeightManifest
// ============================================================================

/// Class 156 `WeightShardEntry`: `#[repr(C)]` Rust Layout Lock, **EXACT 48B**, `align(8)`, 0-pad.
#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct WeightShardEntry {
    pub byte_offset: u64,
    pub byte_len: u64,
    pub numel: u64,
    pub path_id: ParamPathId,
    pub shard_index: u32,
    pub storage_format: StorageFormat,
    pub rank: u8,
    pub flags: u8,
    pub _pad: [u8; 6],
}

const _: () = {
    assert!(core::mem::size_of::<WeightShardEntry>() == 48);
    assert!(core::mem::align_of::<WeightShardEntry>() == 8);
};

impl WeightShardEntry {
    pub const FLAG_BLOCK_QUANTIZED: u8 = 1 << 0;
    pub const FLAG_CANONICAL_TIE: u8 = 1 << 1;
    pub const FLAG_CUSTOM_QUANT: u8 = 1 << 2;

    pub const fn new(
        path_id: ParamPathId,
        shard_index: u32,
        byte_offset: u64,
        byte_len: u64,
        numel: u64,
        storage_format: StorageFormat,
        rank: u8,
    ) -> Self {
        let flags = match storage_format {
            StorageFormat::BlockQuantized(_) => Self::FLAG_BLOCK_QUANTIZED,
            StorageFormat::CustomQuant(_) => Self::FLAG_BLOCK_QUANTIZED | Self::FLAG_CUSTOM_QUANT,
            _ => 0,
        };
        Self {
            byte_offset,
            byte_len,
            numel,
            path_id,
            shard_index,
            storage_format,
            rank,
            flags,
            _pad: [0u8; 6],
        }
    }
}

/// Immutable sharded weight manifest with `synop_hal::pal::PathNormalizer` ZIP-Slip firewall
/// and `O(log K)` binary lookup by [`ParamPathId`].
#[derive(Debug, Clone)]
pub struct ShardedWeightManifest {
    format_family: Arc<str>,
    shard_rel_paths: Box<[Arc<str>]>,
    shard_byte_sizes: Box<[u64]>,
    shard_digests: Box<[[u8; 32]]>,
    entries: Box<[WeightShardEntry]>,
    manifest_fingerprint: u64,
}

impl ShardedWeightManifest {
    pub fn new(
        format_family: impl Into<Arc<str>>,
        raw_shard_paths: &[&str],
        shard_byte_sizes: Vec<u64>,
        shard_digests: Vec<[u8; 32]>,
        mut entries: Vec<WeightShardEntry>,
    ) -> ModelResult<Self> {
        if raw_shard_paths.len() != shard_byte_sizes.len()
            || raw_shard_paths.len() != shard_digests.len()
        {
            return Err(ModelError::ManifestValidationFailed(
                "shard paths/sizes/digests length mismatch".to_string(),
            ));
        }
        // ZIP-Slip firewall via synop-hal 040::PathNormalizer
        let mut normalized: Vec<Arc<str>> = Vec::with_capacity(raw_shard_paths.len());
        for &raw in raw_shard_paths {
            let safe = PathNormalizer::normalize_archive_entry(raw).map_err(|e| {
                ModelError::ManifestValidationFailed(format!(
                    "ZIP-Slip / invalid shard path '{raw}': {e:?}"
                ))
            })?;
            normalized.push(Arc::from(safe.as_str()));
        }
        entries.sort_by_key(|e| e.path_id);
        for w in entries.windows(2) {
            if w[0].path_id == w[1].path_id {
                return Err(ModelError::ManifestValidationFailed(format!(
                    "duplicate ParamPathId {:?} in manifest",
                    w[0].path_id
                )));
            }
        }
        for e in &entries {
            let s_idx = e.shard_index as usize;
            if s_idx >= shard_byte_sizes.len() {
                return Err(ModelError::ManifestValidationFailed(format!(
                    "entry shard_index {s_idx} out of bounds"
                )));
            }
            let end = e
                .byte_offset
                .checked_add(e.byte_len)
                .ok_or_else(|| ModelError::ManifestValidationFailed("u64 offset overflow".into()))?;
            if end > shard_byte_sizes[s_idx] {
                return Err(ModelError::ManifestValidationFailed(format!(
                    "entry [{}, {}) exceeds shard[{s_idx}] len {}",
                    e.byte_offset, end, shard_byte_sizes[s_idx]
                )));
            }
        }

        let ff: Arc<str> = format_family.into();
        let mut hasher = Blake2b256::with_personalization(Some(b"SynOP-Mnft-v1.3\0"));
        hasher.update(ff.as_bytes());
        for (p, &sz) in normalized.iter().zip(shard_byte_sizes.iter()) {
            hasher.update(p.as_bytes());
            hasher.update_u64(sz);
        }
        for d in &shard_digests {
            hasher.update(d);
        }
        for e in &entries {
            hasher.update_u32(e.path_id.raw());
            hasher.update_u64(e.byte_offset);
            hasher.update_u64(e.byte_len);
        }
        let manifest_fingerprint = hasher.finalize_u64();

        Ok(Self {
            format_family: ff,
            shard_rel_paths: normalized.into_boxed_slice(),
            shard_byte_sizes: shard_byte_sizes.into_boxed_slice(),
            shard_digests: shard_digests.into_boxed_slice(),
            entries: entries.into_boxed_slice(),
            manifest_fingerprint,
        })
    }

    pub fn lookup(&self, id: ParamPathId) -> Option<&WeightShardEntry> {
        self.entries
            .binary_search_by_key(&id, |e| e.path_id)
            .ok()
            .map(|idx| &self.entries[idx])
    }

    pub fn entries(&self) -> &[WeightShardEntry] {
        &self.entries
    }

    pub fn shard_rel_paths(&self) -> &[Arc<str>] {
        &self.shard_rel_paths
    }

    pub fn shard_byte_sizes(&self) -> &[u64] {
        &self.shard_byte_sizes
    }

    pub fn shard_digests(&self) -> &[[u8; 32]] {
        &self.shard_digests
    }

    pub fn format_family(&self) -> &str {
        &self.format_family
    }

    pub const fn manifest_fingerprint(&self) -> u64 {
        self.manifest_fingerprint
    }

    pub fn total_bytes(&self) -> u64 {
        self.shard_byte_sizes.iter().sum()
    }

    pub fn validate_against_registry(&self, registry: &NetRegistry) -> ModelResult<()> {
        let paths = registry.path_registry();
        for e in self.entries.iter() {
            let desc = paths.require(e.path_id)?;
            if desc.numel as u64 != e.numel {
                return Err(ModelError::ManifestValidationFailed(format!(
                    "numel mismatch for {}: registry={}, manifest={}",
                    desc.canonical_path, desc.numel, e.numel
                )));
            }
            if desc.storage_format != e.storage_format {
                return Err(ModelError::ManifestValidationFailed(format!(
                    "storage_format mismatch for {}: registry={:?}, manifest={:?}",
                    desc.canonical_path, desc.storage_format, e.storage_format
                )));
            }
        }
        Ok(())
    }
}
