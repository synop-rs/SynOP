use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::{ComputeContext, DenseTensor};
use synop_dtype::StorageFormat;
use synop_io::{
    deserialize_safetensors, gguf::ggml_type_to_storage_format, GgufFile, MmapFile,
};

use crate::blake2b::Blake2b256;
use crate::topology::{tensor_shape_i64, ModelError, ModelResult, NetRegistry, ParamPathId};

use super::manifest::{ShardedWeightManifest, WeightShardEntry};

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

type SafetensorsTensorRecord = (Vec<i64>, StorageFormat, Vec<u8>, Vec<f32>, Option<f32>);
type QuantizedTensorRecord = (StorageFormat, Vec<u8>, Vec<f32>, Option<f32>);

/// Concrete `Safetensors` v1 weight source backed by `synop-io` (zero external crates).
/// Preserves optional split quantization scales (`quant_scales` + `quant_tensor_scale`) via Layer 1
/// `DenseTensor::from_raw_bytes_with_scales`.
pub struct SafetensorsWeightSource {
    manifest: ShardedWeightManifest,
    tensors_by_id: BTreeMap<ParamPathId, SafetensorsTensorRecord>,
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
    tensors_by_id: BTreeMap<ParamPathId, QuantizedTensorRecord>,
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
