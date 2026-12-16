//! Layer 2 (`synop-io`) Node-API v9 bindings:
//! - Safetensors v1 binary serializer, parser, and disk save/load
//! - GGUF v3 binary writer (`NativeGgufWriter`) & parser (`NativeGgufFile`)
//! - Zero-copy OS memory-mapped file reader (`NativeMmapFile`)
//! - Parallel DataLoader & samplers (`io_build_sample_indices`, `io_parallel_batch_indices`,
//!   `io_map_parallel_batches`)

use std::collections::HashMap;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_dtype::ScalarDType;
use synop_io::gguf::{
    ggml_tensor_byte_len as rust_ggml_tensor_byte_len,
    ggml_type_to_storage_format as rust_ggml_type_to_storage_format,
};
use synop_io::{
    build_sample_indices as rust_build_sample_indices,
    deserialize_safetensors as rust_deserialize_safetensors,
    load_safetensors as rust_load_safetensors,
    serialize_safetensors_with_metadata as rust_serialize_safetensors_with_metadata,
    DataLoaderConfig, GgufFile, GgufMetaValue, GgufTensorInfo, GgufWriter, IoError, MapDataset,
    MmapFile, ParallelDataLoader, SamplerKind, VecDataset, GGML_TYPE_BF16, GGML_TYPE_F16,
    GGML_TYPE_F32, GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K,
    GGML_TYPE_Q6_K, GGML_TYPE_Q8_0,
};

use crate::{cpu_ctx, NativeTensor};

fn io_err(e: IoError) -> Error {
    match e {
        IoError::InvalidFormat(msg) => Error::new(Status::InvalidArg, msg),
        IoError::Io(ioe) => Error::new(Status::GenericFailure, ioe.to_string()),
        IoError::Compute(ce) => Error::new(Status::GenericFailure, format!("compute error: {ce:?}")),
    }
}

// ============================================================================
// Safetensors v1
// ============================================================================

/// Owned dictionary of deserialized tensors from Safetensors v1.
#[napi]
pub struct NativeSafetensorsBundle {
    map: HashMap<String, synop_compute::DenseTensor>,
}

#[napi]
impl NativeSafetensorsBundle {
    #[napi]
    pub fn keys(&self) -> Vec<String> {
        let mut ks: Vec<String> = self.map.keys().cloned().collect();
        ks.sort();
        ks
    }

    #[napi(getter)]
    pub fn length(&self) -> u32 {
        self.map.len() as u32
    }

    #[napi]
    pub fn get(&self, name: String) -> Option<NativeTensor> {
        self.map
            .get(&name)
            .map(|t| NativeTensor::from_inner(t.clone()))
    }
}

#[napi]
pub fn io_serialize_safetensors(
    names: Vec<String>,
    tensors: Vec<&NativeTensor>,
    meta_keys: Option<Vec<String>>,
    meta_vals: Option<Vec<String>>,
) -> Result<Buffer> {
    if names.len() != tensors.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "names and tensors must have equal length",
        ));
    }
    let ctx = cpu_ctx()?;
    let mut owned = Vec::with_capacity(names.len());
    for (name, t) in names.into_iter().zip(tensors.into_iter()) {
        owned.push((name, t.tensor_ref()?.clone()));
    }
    let tensor_refs: Vec<(&str, &synop_compute::DenseTensor)> =
        owned.iter().map(|(k, v)| (k.as_str(), v)).collect();
    let mk = meta_keys.unwrap_or_default();
    let mv = meta_vals.unwrap_or_default();
    if mk.len() != mv.len() {
        return Err(Error::new(
            Status::InvalidArg,
            "metaKeys and metaVals must have equal length",
        ));
    }
    let meta_refs: Vec<(&str, &str)> = mk
        .iter()
        .zip(mv.iter())
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let bytes = rust_serialize_safetensors_with_metadata(&tensor_refs, &meta_refs, &ctx)
        .map_err(io_err)?;
    Ok(Buffer::from(bytes))
}

#[napi]
pub fn io_deserialize_safetensors(data: Buffer) -> Result<NativeSafetensorsBundle> {
    let ctx = cpu_ctx()?;
    let map = rust_deserialize_safetensors(data.as_ref(), &ctx).map_err(io_err)?;
    Ok(NativeSafetensorsBundle { map })
}

#[napi]
pub fn io_save_safetensors(
    path: String,
    names: Vec<String>,
    tensors: Vec<&NativeTensor>,
    meta_keys: Option<Vec<String>>,
    meta_vals: Option<Vec<String>>,
) -> Result<()> {
    let buf = io_serialize_safetensors(names, tensors, meta_keys, meta_vals)?;
    std::fs::write(&path, buf.as_ref())
        .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
    Ok(())
}

#[napi]
pub fn io_load_safetensors(path: String) -> Result<NativeSafetensorsBundle> {
    let ctx = cpu_ctx()?;
    let map = rust_load_safetensors(&path, &ctx).map_err(io_err)?;
    Ok(NativeSafetensorsBundle { map })
}

// ============================================================================
// GGUF v3
// ============================================================================

#[napi(object)]
pub struct GgmlConstants {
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

#[napi]
pub fn io_ggml_constants() -> GgmlConstants {
    GgmlConstants {
        f32: GGML_TYPE_F32,
        f16: GGML_TYPE_F16,
        bf16: GGML_TYPE_BF16,
        q4_0: GGML_TYPE_Q4_0,
        q8_0: GGML_TYPE_Q8_0,
        q4_k: GGML_TYPE_Q4_K,
        q5_k: GGML_TYPE_Q5_K,
        q6_k: GGML_TYPE_Q6_K,
        iq2_xxs: GGML_TYPE_IQ2_XXS,
    }
}

#[napi]
pub fn io_ggml_type_to_storage_format(ggml_type: u32) -> Option<String> {
    rust_ggml_type_to_storage_format(ggml_type).map(|sf| format!("{sf:?}"))
}

#[napi]
pub fn io_ggml_tensor_byte_len(ggml_type: u32, numel: BigInt) -> Option<i64> {
    rust_ggml_tensor_byte_len(ggml_type, numel.get_u64().1).map(|n| n as i64)
}

#[napi(object)]
pub struct GgufTensorInfoObj {
    pub name: String,
    pub dims: Vec<i64>,
    pub ggml_type: u32,
    pub storage_format: Option<String>,
    pub offset: i64,
    pub byte_len: i64,
}

impl From<&GgufTensorInfo> for GgufTensorInfoObj {
    fn from(info: &GgufTensorInfo) -> Self {
        Self {
            name: info.name.clone(),
            dims: info.dims.iter().map(|&d| d as i64).collect(),
            ggml_type: info.ggml_type,
            storage_format: info.storage_format.map(|sf| format!("{sf:?}")),
            offset: info.offset as i64,
            byte_len: info.byte_len as i64,
        }
    }
}

#[napi(object)]
pub struct GgufMetaEntry {
    pub key: String,
    pub kind: String,
    pub value: String,
}

#[napi]
pub struct NativeGgufWriter {
    inner: GgufWriter,
}

#[napi]
impl NativeGgufWriter {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: GgufWriter::new(),
        }
    }

    #[napi]
    pub fn add_meta_str(&mut self, key: String, val: String) {
        self.inner.add_meta_str(&key, &val);
    }

    #[napi]
    pub fn add_meta_u32(&mut self, key: String, val: u32) {
        self.inner.add_meta_u32(&key, val);
    }

    #[napi]
    pub fn add_meta_f32(&mut self, key: String, val: f64) {
        self.inner.add_meta_f32(&key, val as f32);
    }

    #[napi]
    pub fn add_meta_bool(&mut self, key: String, val: bool) {
        self.inner.add_meta_bool(&key, val);
    }

    #[napi]
    pub fn add_tensor(&mut self, name: String, dims: Vec<i64>, ggml_type: u32, data: Buffer) {
        let d: Vec<u64> = dims.into_iter().map(|x| x as u64).collect();
        self.inner
            .add_tensor(&name, d, ggml_type, data.as_ref().to_vec());
    }

    #[napi]
    pub fn add_dense_tensor(&mut self, name: String, tensor: &NativeTensor) -> Result<()> {
        let ctx = cpu_ctx()?;
        let t = tensor.tensor_ref()?;
        let dims: Vec<u64> = t.dims()[..t.rank()].iter().map(|&d| d as u64).collect();
        match t.dtype() {
            ScalarDType::F32 => {
                let vals = t
                    .to_f32_vec(&ctx)
                    .map_err(|e| Error::new(Status::GenericFailure, format!("{e:?}")))?;
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.inner.add_tensor(&name, dims, GGML_TYPE_F32, bytes);
                Ok(())
            }
            ScalarDType::BF16 => {
                let vals = t
                    .to_bf16_vec(&ctx)
                    .map_err(|e| Error::new(Status::GenericFailure, format!("{e:?}")))?;
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.inner.add_tensor(&name, dims, GGML_TYPE_BF16, bytes);
                Ok(())
            }
            other => Err(Error::new(
                Status::InvalidArg,
                format!("add_dense_tensor supports F32/BF16, got {other:?}"),
            )),
        }
    }

    #[napi]
    pub fn finish_bytes(&self) -> Buffer {
        Buffer::from(self.inner.finish_bytes())
    }

    #[napi]
    pub fn save(&self, path: String) -> Result<()> {
        self.inner.save(&path).map_err(io_err)
    }
}

#[napi]
pub struct NativeGgufFile {
    version: u32,
    data_section_offset: usize,
    metadata: HashMap<String, GgufMetaValue>,
    tensors: Vec<GgufTensorInfo>,
    raw: Vec<u8>,
}

impl NativeGgufFile {
    fn from_raw(raw: Vec<u8>) -> Result<Self> {
        let parsed = GgufFile::parse(&raw).map_err(io_err)?;
        Ok(Self {
            version: parsed.version,
            data_section_offset: parsed.data_section_offset,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            raw,
        })
    }
}

#[napi]
impl NativeGgufFile {
    #[napi(factory)]
    pub fn parse(raw: Buffer) -> Result<Self> {
        Self::from_raw(raw.as_ref().to_vec())
    }

    #[napi(factory)]
    pub fn load(path: String) -> Result<Self> {
        let raw =
            std::fs::read(&path).map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Self::from_raw(raw)
    }

    #[napi(getter)]
    pub fn version(&self) -> u32 {
        self.version
    }

    #[napi(getter)]
    pub fn data_section_offset(&self) -> i64 {
        self.data_section_offset as i64
    }

    #[napi]
    pub fn tensor_names(&self) -> Vec<String> {
        self.tensors.iter().map(|t| t.name.clone()).collect()
    }

    #[napi]
    pub fn tensors(&self) -> Vec<GgufTensorInfoObj> {
        self.tensors.iter().map(GgufTensorInfoObj::from).collect()
    }

    #[napi]
    pub fn tensor_info(&self, name: String) -> Option<GgufTensorInfoObj> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .map(GgufTensorInfoObj::from)
    }

    #[napi]
    pub fn tensor_bytes(&self, name: String) -> Option<Buffer> {
        let info = self.tensors.iter().find(|t| t.name == name)?;
        let start = self.data_section_offset + (info.offset as usize);
        let end = start + info.byte_len;
        let slice = self.raw.get(start..end)?;
        Some(Buffer::from(slice.to_vec()))
    }

    #[napi]
    pub fn metadata_entries(&self) -> Vec<GgufMetaEntry> {
        let mut entries: Vec<GgufMetaEntry> = self
            .metadata
            .iter()
            .map(|(k, v)| {
                let (kind, value) = match v {
                    GgufMetaValue::U32(x) => ("u32", x.to_string()),
                    GgufMetaValue::I32(x) => ("i32", x.to_string()),
                    GgufMetaValue::U64(x) => ("u64", x.to_string()),
                    GgufMetaValue::F32(x) => ("f32", x.to_string()),
                    GgufMetaValue::Bool(b) => ("bool", b.to_string()),
                    GgufMetaValue::String(s) => ("string", s.clone()),
                    GgufMetaValue::OtherSkipped => ("skipped", String::new()),
                };
                GgufMetaEntry {
                    key: k.clone(),
                    kind: kind.to_string(),
                    value,
                }
            })
            .collect();
        entries.sort_by(|a, b| a.key.cmp(&b.key));
        entries
    }
}

// ============================================================================
// Zero-Copy OS MmapFile
// ============================================================================

#[napi]
pub struct NativeMmapFile {
    inner: MmapFile,
}

#[napi]
impl NativeMmapFile {
    #[napi(factory)]
    pub fn open(path: String) -> Result<Self> {
        let inner = MmapFile::open(&path)
            .map_err(|e| Error::new(Status::GenericFailure, e.to_string()))?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn length(&self) -> i64 {
        self.inner.len() as i64
    }

    #[napi(getter)]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[napi]
    pub fn read_bytes(&self, offset: Option<u32>, length: Option<u32>) -> Result<Buffer> {
        let bytes = self.inner.as_bytes();
        let off = offset.unwrap_or(0) as usize;
        if off > bytes.len() {
            return Err(Error::new(Status::InvalidArg, "offset out of bounds"));
        }
        let end = match length {
            Some(l) => off.saturating_add(l as usize).min(bytes.len()),
            None => bytes.len(),
        };
        Ok(Buffer::from(bytes[off..end].to_vec()))
    }
}

// ============================================================================
// Parallel DataLoader & Samplers
// ============================================================================

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn io_build_sample_indices(
    dataset_len: u32,
    sampler: Option<String>,
    seed: Option<BigInt>,
    epoch: Option<BigInt>,
    world_size: Option<u32>,
    rank: Option<u32>,
    shuffle: Option<bool>,
    drop_last: Option<bool>,
) -> Result<Vec<u32>> {
    let s = sampler.unwrap_or_else(|| "sequential".to_string());
    let seed_u64 = seed.map_or(42u64, |b| b.get_u64().1);
    let epoch_u64 = epoch.map_or(0u64, |b| b.get_u64().1);
    let sk = match s.to_ascii_lowercase().as_str() {
        "sequential" => SamplerKind::Sequential,
        "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle {
            seed: seed_u64,
            epoch: epoch_u64,
        },
        "distributed" | "distributed_shard" => SamplerKind::DistributedShard {
            world_size: world_size.unwrap_or(1) as usize,
            rank: rank.unwrap_or(0) as usize,
            seed: seed_u64,
            epoch: epoch_u64,
            shuffle: shuffle.unwrap_or(true),
            drop_last: drop_last.unwrap_or(false),
        },
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!(
                    "unknown sampler '{other}' (expected sequential/philox_shuffle/distributed_shard)"
                ),
            ))
        }
    };
    Ok(rust_build_sample_indices(dataset_len as usize, sk)
        .into_iter()
        .map(|i| i as u32)
        .collect())
}

#[napi]
#[allow(clippy::too_many_arguments)]
pub fn io_parallel_batch_indices(
    dataset_len: u32,
    batch_size: Option<u32>,
    num_workers: Option<u32>,
    drop_last: Option<bool>,
    sampler: Option<String>,
    seed: Option<BigInt>,
    epoch: Option<BigInt>,
) -> Result<Vec<Vec<u32>>> {
    let s = sampler.unwrap_or_else(|| "sequential".to_string());
    let seed_u64 = seed.map_or(42u64, |b| b.get_u64().1);
    let epoch_u64 = epoch.map_or(0u64, |b| b.get_u64().1);
    let sk = match s.to_ascii_lowercase().as_str() {
        "sequential" => SamplerKind::Sequential,
        "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle {
            seed: seed_u64,
            epoch: epoch_u64,
        },
        other => {
            return Err(Error::new(
                Status::InvalidArg,
                format!("unknown sampler '{other}' (expected sequential/philox_shuffle)"),
            ))
        }
    };
    let ds = Arc::new(VecDataset::new((0..dataset_len as usize).collect::<Vec<usize>>()));
    let cfg = DataLoaderConfig {
        batch_size: batch_size.unwrap_or(32).max(1) as usize,
        num_workers: num_workers.unwrap_or(2).max(1) as usize,
        prefetch_factor: 2,
        drop_last: drop_last.unwrap_or(false),
        sampler: sk,
    };
    let loader = ParallelDataLoader::new(ds, |items| items, cfg);
    Ok(loader
        .iter()
        .map(|b| b.into_iter().map(|i| i as u32).collect())
        .collect())
}

#[napi]
pub fn io_map_parallel_batches(
    values: Vec<f64>,
    scale: Option<f64>,
    offset: Option<f64>,
    batch_size: Option<u32>,
    num_workers: Option<u32>,
) -> Vec<Vec<f64>> {
    let vals: Vec<f32> = values.into_iter().map(|v| v as f32).collect();
    let sc = scale.unwrap_or(1.0) as f32;
    let off = offset.unwrap_or(0.0) as f32;
    let base = VecDataset::new(vals);
    let mapped = Arc::new(MapDataset::new(base, move |_idx, v| v * sc + off));
    let cfg = DataLoaderConfig {
        batch_size: batch_size.unwrap_or(4).max(1) as usize,
        num_workers: num_workers.unwrap_or(2).max(1) as usize,
        prefetch_factor: 2,
        drop_last: false,
        sampler: SamplerKind::Sequential,
    };
    let loader = ParallelDataLoader::new(mapped, |items| items, cfg);
    loader
        .iter()
        .map(|b| b.into_iter().map(|v| v as f64).collect())
        .collect()
}

#[napi(object)]
pub struct IoFormatCatalog {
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
}

/// Live Layer 2 I/O format metadata & compile-time type-coverage witness for all 29 `synop-io` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn io_format_catalog() -> IoFormatCatalog {
    fn _assert_io_dataset<D: synop_io::Dataset>() {}
    let _assert_ds: fn() = _assert_io_dataset::<VecDataset<f32>>;
    let _save_st: fn(
        String,
        &[(&str, &synop_compute::DenseTensor)],
        &synop_compute::ComputeContext,
    ) -> synop_io::IoResult<()> = synop_io::save_safetensors;
    let _ser_st: fn(
        &[(&str, &synop_compute::DenseTensor)],
        &synop_compute::ComputeContext,
    ) -> synop_io::IoResult<Vec<u8>> = synop_io::serialize_safetensors;
    let _witness: Option<(
        synop_io::IoResult<()>,
        synop_io::ParallelDataLoaderIter<Vec<f32>>,
    )> = None;
    IoFormatCatalog {
        ggml_type_f32: GGML_TYPE_F32,
        ggml_type_f16: GGML_TYPE_F16,
        ggml_type_bf16: GGML_TYPE_BF16,
        ggml_type_q4_0: GGML_TYPE_Q4_0,
        ggml_type_q8_0: GGML_TYPE_Q8_0,
        ggml_type_q4_k: GGML_TYPE_Q4_K,
        ggml_type_q5_k: GGML_TYPE_Q5_K,
        ggml_type_q6_k: GGML_TYPE_Q6_K,
        ggml_type_iq2_xxs: GGML_TYPE_IQ2_XXS,
        gguf_tensor_info_bytes: std::mem::size_of::<GgufTensorInfo>() as u32,
        gguf_meta_value_bytes: std::mem::size_of::<GgufMetaValue>() as u32,
        dataloader_config_bytes: std::mem::size_of::<DataLoaderConfig>() as u32,
        sampler_kind_bytes: std::mem::size_of::<SamplerKind>() as u32,
        mmap_file_bytes: std::mem::size_of::<MmapFile>() as u32,
    }
}
