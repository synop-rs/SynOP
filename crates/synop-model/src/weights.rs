//! Class 156 — `crates/synop-model/src/weights.rs`:
//! Strict 3-Way Split Pillar #2 (Zero-Copy WeightBank, 48B WeightShardEntry, ZIP-Slip Guarded
//! ShardedWeightManifest, 0B ZST AliasGroupVerifier, and 0-E0191 WeightSource DIP).

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::StorageFormat;
use synop_hal::pal::PathNormalizer;
use synop_io::{
    deserialize_safetensors, gguf::ggml_type_to_storage_format, GgufFile, MmapFile,
};

use crate::blake2b::Blake2b256;
use crate::topology::{
    tensor_shape_i64, AliasGroupId, ModelError, ModelResult, NetRegistry, NetRole, ParamPathId,
};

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

// ============================================================================
// 0-E0191 Pluggable WeightSource DIP Trait + Concrete Sources
// ============================================================================

/// Dyn-compatible zero-copy weight hydration source (`0 E0191`, `Send + Sync`).
pub trait WeightSource: Send + Sync {
    fn source_kind(&self) -> &'static str;
    fn manifest(&self) -> &ShardedWeightManifest;
    fn hydrate_tensor(
        &self,
        ctx: &ComputeContext,
        entry: &WeightShardEntry,
        shape: &[i64],
    ) -> ModelResult<DenseTensor>;

    fn hydrate_batch(
        &self,
        ctx: &ComputeContext,
        entries: &[(&WeightShardEntry, &[i64])],
        out: &mut Vec<(ParamPathId, DenseTensor)>,
    ) -> ModelResult<()> {
        for &(entry, shape) in entries {
            let t = self.hydrate_tensor(ctx, entry, shape)?;
            out.push((entry.path_id, t));
        }
        Ok(())
    }
}

const _: Option<&dyn WeightSource> = None;

/// Concrete `Safetensors` v1 weight source backed by `synop-io` (zero external crates).
/// Preserves optional split quantization scales (`quant_scales` + `quant_tensor_scale`) via Layer 1
/// `DenseTensor::from_raw_bytes_with_scales`.
pub struct SafetensorsWeightSource {
    manifest: ShardedWeightManifest,
    tensors_by_id: BTreeMap<ParamPathId, (Vec<i64>, StorageFormat, Vec<u8>, Vec<f32>, Option<f32>)>,
}

impl SafetensorsWeightSource {
    /// Zero-copy OS `MmapFile`-backed Safetensors v1 weight source.
    pub fn from_mmap(
        registry: &NetRegistry,
        shard_rel_path: &str,
        mmap: Arc<MmapFile>,
        cpu_ctx: &ComputeContext,
    ) -> ModelResult<Self> {
        Self::from_bytes(registry, shard_rel_path, mmap.as_bytes(), cpu_ctx)
    }

    /// Parses a real Safetensors v1 byte buffer (`synop-io::deserialize_safetensors`) and maps
    /// each tensor onto canonical [`ParamPathId`]s in `registry`.
    pub fn from_bytes(
        registry: &NetRegistry,
        shard_rel_path: &str,
        raw_bytes: &[u8],
        cpu_ctx: &ComputeContext,
    ) -> ModelResult<Self> {
        let loaded = deserialize_safetensors(raw_bytes, cpu_ctx)
            .map_err(|e| ModelError::Io(format!("safetensors parse failed: {e:?}")))?;
        let digest = {
            let mut h = Blake2b256::new();
            h.update(raw_bytes);
            h.finalize()
        };
        let mut entries = Vec::new();
        let mut tensors_by_id = BTreeMap::new();
        let mut cur_off = 0u64;
        for (name, tensor) in loaded {
            if let Some(pid) = registry.path_registry().id_of(&name) {
                let bytes = tensor.to_raw_bytes(cpu_ctx)?;
                let scales = tensor.quant_scales_to_vec(cpu_ctx)?;
                let tensor_scale = tensor.quant_tensor_scale();
                let blen = bytes.len() as u64;
                let entry = WeightShardEntry::new(
                    pid,
                    0,
                    cur_off,
                    blen,
                    tensor.numel() as u64,
                    tensor.storage_format(),
                    tensor.rank() as u8,
                );
                cur_off = cur_off.saturating_add(blen);
                entries.push(entry);
                tensors_by_id.insert(
                    pid,
                    (
                        tensor_shape_i64(&tensor),
                        tensor.storage_format(),
                        bytes,
                        scales,
                        tensor_scale,
                    ),
                );
            }
        }
        let manifest = ShardedWeightManifest::new(
            "safetensors",
            &[shard_rel_path],
            vec![cur_off.max(raw_bytes.len() as u64)],
            vec![digest],
            entries,
        )?;
        Ok(Self {
            manifest,
            tensors_by_id,
        })
    }
}

impl WeightSource for SafetensorsWeightSource {
    fn source_kind(&self) -> &'static str {
        "safetensors_v1"
    }

    fn manifest(&self) -> &ShardedWeightManifest {
        &self.manifest
    }

    fn hydrate_tensor(
        &self,
        ctx: &ComputeContext,
        entry: &WeightShardEntry,
        shape: &[i64],
    ) -> ModelResult<DenseTensor> {
        let (_, fmt, raw, scales, tensor_scale) = self
            .tensors_by_id
            .get(&entry.path_id)
            .ok_or(ModelError::UnknownParamPathId(entry.path_id))?;
        Ok(DenseTensor::from_raw_bytes_with_scales(
            ctx,
            shape,
            *fmt,
            raw,
            scales,
            *tensor_scale,
        )?)
    }
}

/// Format-universal [`WeightSource`] supporting ANY Layer 0 [`StorageFormat`] (Dense, 26× `BlockQuantized`
/// including split-scale NF4/NVFP4/MXFP4/HQQ/AWQ/GPTQ, and OOT `CustomQuant`) via Layer 1
/// `DenseTensor::from_raw_bytes_with_scales`!
pub struct QuantizedMemoryWeightSource {
    manifest: ShardedWeightManifest,
    tensors_by_id: BTreeMap<ParamPathId, (StorageFormat, Vec<u8>, Vec<f32>, Option<f32>)>,
}

impl QuantizedMemoryWeightSource {
    pub fn from_named_tensors(
        registry: &NetRegistry,
        shard_rel_path: &str,
        src_ctx: &ComputeContext,
        named: &[(&str, &DenseTensor)],
    ) -> ModelResult<Self> {
        let mut entries = Vec::with_capacity(named.len());
        let mut tensors_by_id = BTreeMap::new();
        let mut cur_off = 0u64;
        let mut hasher = Blake2b256::new();
        for &(name, tensor) in named {
            let pid = registry.path_registry().require_id(name)?;
            let raw = tensor.to_raw_bytes(src_ctx)?;
            let scales = tensor.quant_scales_to_vec(src_ctx)?;
            let tensor_scale = tensor.quant_tensor_scale();
            hasher.update(&raw);
            let blen = raw.len() as u64;
            entries.push(WeightShardEntry::new(
                pid,
                0,
                cur_off,
                blen,
                tensor.numel() as u64,
                tensor.storage_format(),
                tensor.rank() as u8,
            ));
            cur_off = cur_off.saturating_add(blen);
            tensors_by_id.insert(pid, (tensor.storage_format(), raw, scales, tensor_scale));
        }
        let manifest = ShardedWeightManifest::new(
            "quantized_memory_v1",
            &[shard_rel_path],
            vec![cur_off.max(1)],
            vec![hasher.finalize()],
            entries,
        )?;
        Ok(Self {
            manifest,
            tensors_by_id,
        })
    }
}

impl WeightSource for QuantizedMemoryWeightSource {
    fn source_kind(&self) -> &'static str {
        "quantized_memory_v1"
    }

    fn manifest(&self) -> &ShardedWeightManifest {
        &self.manifest
    }

    fn hydrate_tensor(
        &self,
        ctx: &ComputeContext,
        entry: &WeightShardEntry,
        shape: &[i64],
    ) -> ModelResult<DenseTensor> {
        let (fmt, raw, scales, tensor_scale) = self
            .tensors_by_id
            .get(&entry.path_id)
            .ok_or(ModelError::UnknownParamPathId(entry.path_id))?;
        Ok(DenseTensor::from_raw_bytes_with_scales(
            ctx,
            shape,
            *fmt,
            raw,
            scales,
            *tensor_scale,
        )?)
    }
}

/// Concrete `GGUF` v3 weight source backed by `synop_io::GgufFile` (supports F32/BF16/F16/Q4_0/Q4_K/Q6_K/Q8_0).
pub struct GgufWeightSource {
    manifest: ShardedWeightManifest,
    tensors_by_id: BTreeMap<ParamPathId, (StorageFormat, Vec<u8>)>,
}

impl GgufWeightSource {
    pub fn from_bytes(
        registry: &NetRegistry,
        shard_rel_path: &str,
        raw_bytes: &[u8],
    ) -> ModelResult<Self> {
        let gguf = GgufFile::parse(raw_bytes)
            .map_err(|e| ModelError::Io(format!("GGUF v3 parse failed: {e:?}")))?;
        let digest = {
            let mut h = Blake2b256::new();
            h.update(raw_bytes);
            h.finalize()
        };
        let mut entries = Vec::new();
        let mut tensors_by_id = BTreeMap::new();
        for info in &gguf.tensors {
            if let Some(pid) = registry.path_registry().id_of(&info.name) {
                let desc = registry.path_registry().require(pid)?;
                let raw = gguf
                    .tensor_bytes(&info.name)
                    .ok_or_else(|| ModelError::Io(format!("GGUF missing tensor bytes: {}", info.name)))?;
                let fmt = ggml_type_to_storage_format(info.ggml_type).unwrap_or(desc.storage_format);
                let entry = WeightShardEntry::new(
                    pid,
                    0,
                    info.offset,
                    raw.len() as u64,
                    desc.numel as u64,
                    fmt,
                    desc.shape.len() as u8,
                );
                entries.push(entry);
                tensors_by_id.insert(pid, (fmt, raw.to_vec()));
            }
        }
        let manifest = ShardedWeightManifest::new(
            "gguf_v3",
            &[shard_rel_path],
            vec![raw_bytes.len() as u64],
            vec![digest],
            entries,
        )?;
        Ok(Self {
            manifest,
            tensors_by_id,
        })
    }
}

impl WeightSource for GgufWeightSource {
    fn source_kind(&self) -> &'static str {
        "gguf_v3"
    }

    fn manifest(&self) -> &ShardedWeightManifest {
        &self.manifest
    }

    fn hydrate_tensor(
        &self,
        ctx: &ComputeContext,
        entry: &WeightShardEntry,
        shape: &[i64],
    ) -> ModelResult<DenseTensor> {
        let (fmt, raw) = self
            .tensors_by_id
            .get(&entry.path_id)
            .ok_or(ModelError::UnknownParamPathId(entry.path_id))?;
        Ok(DenseTensor::from_raw_bytes(ctx, shape, *fmt, raw)?)
    }
}

/// Open dyn-compatible SPI (`0 E0191`) for pluggable weight archive format loaders.
pub trait WeightSourceLoader: Send + Sync {
    fn format_family(&self) -> &'static str;
    fn load_from_bytes(
        &self,
        registry: &NetRegistry,
        shard_rel_path: &str,
        raw_bytes: &[u8],
        cpu_ctx: &ComputeContext,
    ) -> ModelResult<Box<dyn WeightSource>>;
}

const _: Option<&dyn WeightSourceLoader> = None;

struct BuiltinSafetensorsLoader;
impl WeightSourceLoader for BuiltinSafetensorsLoader {
    fn format_family(&self) -> &'static str {
        "safetensors"
    }
    fn load_from_bytes(
        &self,
        registry: &NetRegistry,
        shard_rel_path: &str,
        raw_bytes: &[u8],
        cpu_ctx: &ComputeContext,
    ) -> ModelResult<Box<dyn WeightSource>> {
        Ok(Box::new(SafetensorsWeightSource::from_bytes(
            registry,
            shard_rel_path,
            raw_bytes,
            cpu_ctx,
        )?))
    }
}

struct BuiltinGgufLoader;
impl WeightSourceLoader for BuiltinGgufLoader {
    fn format_family(&self) -> &'static str {
        "gguf_v3"
    }
    fn load_from_bytes(
        &self,
        registry: &NetRegistry,
        shard_rel_path: &str,
        raw_bytes: &[u8],
        _cpu_ctx: &ComputeContext,
    ) -> ModelResult<Box<dyn WeightSource>> {
        Ok(Box::new(GgufWeightSource::from_bytes(
            registry,
            shard_rel_path,
            raw_bytes,
        )?))
    }
}

/// Open registry of [`WeightSourceLoader`] plugins (built-in `"safetensors"` & `"gguf_v3"` + OOT loaders).
pub struct WeightSourceRegistry {
    loaders: std::sync::RwLock<BTreeMap<String, Arc<dyn WeightSourceLoader>>>,
}

impl Default for WeightSourceRegistry {
    fn default() -> Self {
        Self::with_builtins()
    }
}

impl WeightSourceRegistry {
    pub fn with_builtins() -> Self {
        let mut map: BTreeMap<String, Arc<dyn WeightSourceLoader>> = BTreeMap::new();
        map.insert("safetensors".to_owned(), Arc::new(BuiltinSafetensorsLoader));
        map.insert("gguf_v3".to_owned(), Arc::new(BuiltinGgufLoader));
        Self {
            loaders: std::sync::RwLock::new(map),
        }
    }

    pub fn register_loader(&self, loader: Arc<dyn WeightSourceLoader>) {
        self.loaders
            .write()
            .unwrap_or_else(|e| e.into_inner())
            .insert(loader.format_family().to_owned(), loader);
    }

    pub fn load_bytes(
        &self,
        format_family: &str,
        registry: &NetRegistry,
        shard_rel_path: &str,
        raw_bytes: &[u8],
        cpu_ctx: &ComputeContext,
    ) -> ModelResult<Box<dyn WeightSource>> {
        let loader = self
            .loaders
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .get(format_family)
            .cloned()
            .ok_or(ModelError::InvalidArgument("unregistered weight format_family"))?;
        loader.load_from_bytes(registry, shard_rel_path, raw_bytes, cpu_ctx)
    }

    pub fn registered_formats(&self) -> Vec<String> {
        self.loaders.read().unwrap_or_else(|e| e.into_inner()).keys().cloned().collect()
    }
}

// ============================================================================
// 0B ZST AliasGroupVerifier, BoundWeightView, WeightBank, WeightBufferBinder
// ============================================================================

/// Stateless 0B Zero-Sized Type proving O(1) physical buffer identity (`raw_ptr + byte_offset`)
/// across all weight-tied parameter groups (turning silent tying cuts into immediate errors).
#[derive(Debug, Clone, Copy, Default)]
pub struct AliasGroupVerifier;

const _: () = {
    assert!(core::mem::size_of::<AliasGroupVerifier>() == 0);
};

impl AliasGroupVerifier {
    pub fn verify_all_groups(
        registry: &NetRegistry,
        slots: &[Option<DenseTensor>],
    ) -> ModelResult<()> {
        for &group in registry.path_registry().alias_groups().keys() {
            Self::verify_single_group(registry, group, slots)?;
        }
        Ok(())
    }

    pub fn verify_single_group(
        registry: &NetRegistry,
        group: AliasGroupId,
        slots: &[Option<DenseTensor>],
    ) -> ModelResult<()> {
        let Some(members) = registry.path_registry().group_members(group) else {
            return Ok(());
        };
        if members.len() < 2 {
            return Ok(());
        }
        let first = slots[members[0].dense_index()].as_ref().ok_or_else(|| {
            ModelError::AliasGroupMismatch {
                group,
                detail: format!("canonical member {:?} unbound", members[0]),
            }
        })?;
        let base_ptr = first.buffer().raw_ptr();
        let base_dev = first.device();
        let base_len = first.byte_len();
        for &m in &members[1..] {
            let t = slots[m.dense_index()].as_ref().ok_or_else(|| {
                ModelError::AliasGroupMismatch {
                    group,
                    detail: format!("tied member {m:?} unbound"),
                }
            })?;
            if t.buffer().raw_ptr() != base_ptr
                || t.device() != base_dev
                || t.byte_len() != base_len
            {
                return Err(ModelError::AliasGroupMismatch {
                    group,
                    detail: format!(
                        "VA/device break: canonical=0x{base_ptr:x}@{base_dev:?}, member {m:?}=0x{:x}@{:?}",
                        t.buffer().raw_ptr(),
                        t.device()
                    ),
                });
            }
        }
        Ok(())
    }

    /// Zero-copy `Arc` buffer clone propagating the canonical tied weight across all group members.
    pub fn propagate_canonical_tie(
        registry: &NetRegistry,
        group: AliasGroupId,
        canonical_tensor: &DenseTensor,
        slots: &mut [Option<DenseTensor>],
    ) -> ModelResult<()> {
        let Some(members) = registry.path_registry().group_members(group) else {
            return Ok(());
        };
        for &m in members {
            slots[m.dense_index()] = Some(canonical_tensor.clone());
        }
        Ok(())
    }
}

/// Read-only export view (`0 id() keys`, `0 Pickle`) for checkpointing & translators.
#[derive(Clone, Copy)]
pub struct BoundWeightView<'a> {
    pub canonical_path: &'a str,
    pub tensor: &'a DenseTensor,
    pub path_id: ParamPathId,
    pub alias_group: Option<AliasGroupId>,
    pub role: NetRole,
    pub is_canonical_tie_owner: bool,
    pub is_read_only: bool,
}

/// Immutable / CoW dense parameter bank (`O(1)` lookup by [`ParamPathId`]).
/// Aliases: `WeightBufferView` / `IWeightBufferView` (P9-R2).
#[derive(Clone)]
pub struct WeightBank {
    registry: Arc<NetRegistry>,
    slots: Arc<[Option<DenseTensor>]>,
    pinned_mmaps: Arc<[Arc<MmapFile>]>,
    epoch: u64,
    bound_count: usize,
    is_frozen_readonly: bool,
}

pub type WeightBufferView = WeightBank;

impl WeightBank {
    pub fn registry(&self) -> &Arc<NetRegistry> {
        &self.registry
    }

    pub fn get(&self, id: ParamPathId) -> Option<&DenseTensor> {
        self.slots.get(id.dense_index()).and_then(|o| o.as_ref())
    }

    pub fn require(&self, id: ParamPathId) -> ModelResult<&DenseTensor> {
        self.get(id).ok_or(ModelError::UnknownParamPathId(id))
    }

    pub fn cow_replace(&self, updates: &[(ParamPathId, DenseTensor)]) -> ModelResult<Self> {
        if self.is_frozen_readonly {
            return Err(ModelError::ReadOnlyWeightBank);
        }
        let mut next: Vec<Option<DenseTensor>> = self.slots.iter().cloned().collect();
        for (id, t) in updates {
            let desc = self.registry.path_registry().require(*id)?;
            let t_shape = tensor_shape_i64(t);
            if t_shape.as_slice() != desc.shape.as_ref() || t.storage_format() != desc.storage_format {
                return Err(ModelError::InvalidArgumentDetail(format!(
                    "cow_replace mismatch for {}: expected {:?}/{:?}, got {:?}/{:?}",
                    desc.canonical_path,
                    desc.shape,
                    desc.storage_format,
                    t_shape,
                    t.storage_format()
                )));
            }
            if let Some(group) = desc.alias_group {
                AliasGroupVerifier::propagate_canonical_tie(&self.registry, group, t, &mut next)?;
            } else {
                next[id.dense_index()] = Some(t.clone());
            }
        }
        AliasGroupVerifier::verify_all_groups(&self.registry, &next)?;
        let bound_count = next.iter().filter(|s| s.is_some()).count();
        Ok(Self {
            registry: Arc::clone(&self.registry),
            slots: Arc::from(next.into_boxed_slice()),
            pinned_mmaps: Arc::clone(&self.pinned_mmaps),
            epoch: self.epoch + 1,
            bound_count,
            is_frozen_readonly: false,
        })
    }

    pub fn expose_raw_views(&self) -> impl Iterator<Item = BoundWeightView<'_>> {
        self.registry
            .path_registry()
            .params()
            .iter()
            .filter_map(move |desc| {
                let tensor = self.slots[desc.id.dense_index()].as_ref()?;
                Some(BoundWeightView {
                    canonical_path: desc.canonical_path.as_ref(),
                    tensor,
                    path_id: desc.id,
                    alias_group: desc.alias_group,
                    role: desc.role,
                    is_canonical_tie_owner: desc.is_canonical_tie_owner,
                    is_read_only: self.is_frozen_readonly,
                })
            })
    }

    /// Exports only unique physical tensors (skipping non-owner tied aliases to avoid checkpoint bloat).
    pub fn expose_unique_canonical_views(&self) -> impl Iterator<Item = BoundWeightView<'_>> {
        self.expose_raw_views()
            .filter(|v| v.alias_group.is_none() || v.is_canonical_tie_owner)
    }

    pub fn verify_complete(&self) -> ModelResult<()> {
        let expected = self.registry.path_registry().len();
        if self.bound_count != expected {
            return Err(ModelError::IncompleteWeightBinding {
                expected,
                actual: self.bound_count,
            });
        }
        Ok(())
    }

    pub const fn epoch(&self) -> u64 {
        self.epoch
    }

    pub const fn bound_count(&self) -> usize {
        self.bound_count
    }

    pub const fn is_frozen_readonly(&self) -> bool {
        self.is_frozen_readonly
    }

    /// Total unique physical bytes (tied weights counted once!).
    pub fn total_physical_bytes(&self) -> u64 {
        self.expose_unique_canonical_views()
            .map(|v| v.tensor.byte_len() as u64)
            .sum()
    }
}

impl ParamOverlayResolver for WeightBank {
    fn resolve_param(
        &self,
        _ctx: &ComputeContext,
        id: ParamPathId,
        base: &DenseTensor,
    ) -> ModelResult<DenseTensor> {
        Ok(self.get(id).cloned().unwrap_or_else(|| base.clone()))
    }

    fn has_overlay(&self, id: ParamPathId) -> bool {
        self.get(id).is_some()
    }

    fn overlay_epoch(&self) -> u64 {
        self.epoch
    }

    fn active_adapter_tag(&self) -> Option<u64> {
        None
    }
}

/// Atomic all-or-nothing O(K) zero-copy weight binder.
pub struct WeightBufferBinder {
    registry: Arc<NetRegistry>,
    require_full_coverage: bool,
    verify_alias_groups: bool,
    freeze_readonly: bool,
}

impl WeightBufferBinder {
    pub fn new(registry: Arc<NetRegistry>) -> Self {
        Self {
            registry,
            require_full_coverage: true,
            verify_alias_groups: true,
            freeze_readonly: true,
        }
    }

    pub const fn with_full_coverage(mut self, req: bool) -> Self {
        self.require_full_coverage = req;
        self
    }

    pub const fn with_alias_verification(mut self, on: bool) -> Self {
        self.verify_alias_groups = on;
        self
    }

    pub const fn with_freeze_readonly(mut self, ro: bool) -> Self {
        self.freeze_readonly = ro;
        self
    }

    pub fn bind_from_source(
        &self,
        ctx: &ComputeContext,
        source: &dyn WeightSource,
        epoch: u64,
    ) -> ModelResult<WeightBank> {
        let manifest = source.manifest();
        manifest.validate_against_registry(&self.registry)?;
        let paths = self.registry.path_registry();
        let mut reqs: Vec<(&WeightShardEntry, &[i64])> =
            Vec::with_capacity(manifest.entries().len());
        for e in manifest.entries() {
            let desc = paths.require(e.path_id)?;
            reqs.push((e, desc.shape.as_ref()));
        }
        let mut hydrated = Vec::with_capacity(reqs.len());
        source.hydrate_batch(ctx, &reqs, &mut hydrated)?;
        self.bind_batch_tensors(&hydrated, Vec::new(), epoch)
    }

    pub fn bind_batch_tensors(
        &self,
        bindings: &[(ParamPathId, DenseTensor)],
        pinned_mmaps: Vec<Arc<MmapFile>>,
        epoch: u64,
    ) -> ModelResult<WeightBank> {
        let paths = self.registry.path_registry();
        let mut slots: Vec<Option<DenseTensor>> = vec![None; paths.len()];
        for (id, t) in bindings {
            let desc = paths.require(*id)?;
            let t_shape = tensor_shape_i64(t);
            if t_shape.as_slice() != desc.shape.as_ref() || t.storage_format() != desc.storage_format {
                return Err(ModelError::InvalidArgumentDetail(format!(
                    "bind mismatch for {}: expected {:?}/{:?}, got {:?}/{:?}",
                    desc.canonical_path,
                    desc.shape,
                    desc.storage_format,
                    t_shape,
                    t.storage_format()
                )));
            }
            slots[id.dense_index()] = Some(t.clone());
        }

        // Propagate canonical tied tensors if only the canonical owner was supplied in the source.
        for (&gid, members) in paths.alias_groups() {
            if let Some(canon) = slots[members[0].dense_index()].clone() {
                let any_missing = members[1..].iter().any(|m| slots[m.dense_index()].is_none());
                if any_missing {
                    AliasGroupVerifier::propagate_canonical_tie(
                        &self.registry,
                        gid,
                        &canon,
                        &mut slots,
                    )?;
                }
            }
        }

        let bound_count = slots.iter().filter(|s| s.is_some()).count();
        if self.require_full_coverage && bound_count != paths.len() {
            return Err(ModelError::IncompleteWeightBinding {
                expected: paths.len(),
                actual: bound_count,
            });
        }
        if self.verify_alias_groups {
            AliasGroupVerifier::verify_all_groups(&self.registry, &slots)?;
        }
        Ok(WeightBank {
            registry: Arc::clone(&self.registry),
            slots: Arc::from(slots.into_boxed_slice()),
            pinned_mmaps: Arc::from(pinned_mmaps.into_boxed_slice()),
            epoch,
            bound_count,
            is_frozen_readonly: self.freeze_readonly,
        })
    }

    pub fn bind_batch_by_name(
        &self,
        named: &[(&str, DenseTensor)],
        pinned_mmaps: Vec<Arc<MmapFile>>,
        epoch: u64,
    ) -> ModelResult<WeightBank> {
        let paths = self.registry.path_registry();
        let mut resolved = Vec::with_capacity(named.len());
        for (name, t) in named {
            let id = paths.require_id(name)?;
            resolved.push((id, t.clone()));
        }
        self.bind_batch_tensors(&resolved, pinned_mmaps, epoch)
    }
}
