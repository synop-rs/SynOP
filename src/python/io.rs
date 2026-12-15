//! Layer 2 (`synop-io`) PyO3 bindings exposed as `synop._core.io`:
//! - Official HuggingFace `Safetensors` v1 binary serializer, parser & mmap disk loader
//! - Official `llama.cpp` `GGUF` v3 binary writer & parser (`GgufWriter`, `GgufFile`, `GgufTensorInfo`)

use std::collections::HashMap;

use pyo3::exceptions::{PyIOError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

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
    GGML_TYPE_F32,
    GGML_TYPE_IQ2_XXS, GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K,
    GGML_TYPE_Q8_0,
};

use super::foundation::PyStorageFormat;
use super::{cpu_ctx, PyTensor};

fn io_err(e: IoError) -> PyErr {
    match e {
        IoError::Io(ioe) => PyIOError::new_err(ioe.to_string()),
        IoError::InvalidFormat(msg) => PyValueError::new_err(msg),
        IoError::Compute(ce) => PyRuntimeError::new_err(format!("compute error: {ce:?}")),
    }
}

// ============================================================================
// Safetensors v1
// ============================================================================

#[pyfunction]
#[pyo3(signature = (tensors, metadata=None))]
fn serialize_safetensors<'py>(
    py: Python<'py>,
    tensors: HashMap<String, PyRef<'_, PyTensor>>,
    metadata: Option<HashMap<String, String>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let ctx = cpu_ctx()?;
    let owned_tensors: Vec<(String, synop_compute::DenseTensor)> = tensors
        .into_iter()
        .map(|(k, v)| (k, v.inner.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &synop_compute::DenseTensor)> = owned_tensors
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let meta_vec: Vec<(String, String)> = metadata.unwrap_or_default().into_iter().collect();
    let meta_refs: Vec<(&str, &str)> = meta_vec
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let bytes = rust_serialize_safetensors_with_metadata(&tensor_refs, &meta_refs, &ctx)
        .map_err(io_err)?;
    Ok(PyBytes::new(py, &bytes))
}

#[pyfunction]
fn deserialize_safetensors(data: &[u8]) -> PyResult<HashMap<String, PyTensor>> {
    let ctx = cpu_ctx()?;
    let map = rust_deserialize_safetensors(data, &ctx).map_err(io_err)?;
    Ok(map
        .into_iter()
        .map(|(k, inner)| (k, PyTensor { inner }))
        .collect())
}

#[pyfunction]
#[pyo3(signature = (path, tensors, metadata=None))]
fn save_safetensors(
    path: &str,
    tensors: HashMap<String, PyRef<'_, PyTensor>>,
    metadata: Option<HashMap<String, String>>,
) -> PyResult<()> {
    let ctx = cpu_ctx()?;
    let owned_tensors: Vec<(String, synop_compute::DenseTensor)> = tensors
        .into_iter()
        .map(|(k, v)| (k, v.inner.clone()))
        .collect();
    let tensor_refs: Vec<(&str, &synop_compute::DenseTensor)> = owned_tensors
        .iter()
        .map(|(k, v)| (k.as_str(), v))
        .collect();
    let meta_vec: Vec<(String, String)> = metadata.unwrap_or_default().into_iter().collect();
    let meta_refs: Vec<(&str, &str)> = meta_vec
        .iter()
        .map(|(k, v)| (k.as_str(), v.as_str()))
        .collect();
    let bytes = rust_serialize_safetensors_with_metadata(&tensor_refs, &meta_refs, &ctx)
        .map_err(io_err)?;
    std::fs::write(path, bytes).map_err(|e| PyIOError::new_err(e.to_string()))?;
    Ok(())
}

#[pyfunction]
fn load_safetensors(path: &str) -> PyResult<HashMap<String, PyTensor>> {
    let ctx = cpu_ctx()?;
    let map = rust_load_safetensors(path, &ctx).map_err(io_err)?;
    Ok(map
        .into_iter()
        .map(|(k, inner)| (k, PyTensor { inner }))
        .collect())
}

// ============================================================================
// GGUF v3
// ============================================================================

#[pyfunction]
fn ggml_type_to_storage_format(ggml_type: u32) -> Option<PyStorageFormat> {
    rust_ggml_type_to_storage_format(ggml_type).map(|inner| PyStorageFormat { inner })
}

#[pyfunction]
fn ggml_tensor_byte_len(ggml_type: u32, numel: u64) -> Option<usize> {
    rust_ggml_tensor_byte_len(ggml_type, numel)
}

#[pyclass(name = "GgufTensorInfo", frozen)]
#[derive(Clone)]
pub struct PyGgufTensorInfo {
    inner: GgufTensorInfo,
}

#[pymethods]
impl PyGgufTensorInfo {
    #[getter]
    fn name(&self) -> &str {
        &self.inner.name
    }
    #[getter]
    fn dims(&self) -> Vec<u64> {
        self.inner.dims.clone()
    }
    #[getter]
    fn ggml_type(&self) -> u32 {
        self.inner.ggml_type
    }
    #[getter]
    fn storage_format(&self) -> Option<PyStorageFormat> {
        self.inner
            .storage_format
            .map(|inner| PyStorageFormat { inner })
    }
    #[getter]
    fn offset(&self) -> u64 {
        self.inner.offset
    }
    #[getter]
    fn byte_len(&self) -> usize {
        self.inner.byte_len
    }

    fn __repr__(&self) -> String {
        format!(
            "GgufTensorInfo(name='{}', dims={:?}, ggml_type={}, byte_len={})",
            self.inner.name, self.inner.dims, self.inner.ggml_type, self.inner.byte_len
        )
    }
}

#[pyclass(name = "GgufWriter")]
pub struct PyGgufWriter {
    inner: GgufWriter,
}

#[pymethods]
impl PyGgufWriter {
    #[new]
    fn new() -> Self {
        Self {
            inner: GgufWriter::new(),
        }
    }

    fn add_meta_str(&mut self, key: &str, val: &str) {
        self.inner.add_meta_str(key, val);
    }

    fn add_meta_u32(&mut self, key: &str, val: u32) {
        self.inner.add_meta_u32(key, val);
    }

    fn add_meta_f32(&mut self, key: &str, val: f32) {
        self.inner.add_meta_f32(key, val);
    }

    fn add_meta_bool(&mut self, key: &str, val: bool) {
        self.inner.add_meta_bool(key, val);
    }

    fn add_tensor(&mut self, name: &str, dims: Vec<u64>, ggml_type: u32, data: &[u8]) {
        self.inner.add_tensor(name, dims, ggml_type, data.to_vec());
    }

    fn add_dense_tensor(&mut self, name: &str, tensor: &PyTensor) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        let dims: Vec<u64> = tensor.inner.dims()[..tensor.inner.rank()]
            .iter()
            .map(|&d| d as u64)
            .collect();
        match tensor.inner.dtype() {
            ScalarDType::F32 => {
                let vals = tensor
                    .inner
                    .to_f32_vec(&ctx)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                let mut bytes = Vec::with_capacity(vals.len() * 4);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.inner.add_tensor(name, dims, GGML_TYPE_F32, bytes);
                Ok(())
            }
            ScalarDType::BF16 => {
                let vals = tensor
                    .inner
                    .to_bf16_vec(&ctx)
                    .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
                let mut bytes = Vec::with_capacity(vals.len() * 2);
                for v in vals {
                    bytes.extend_from_slice(&v.to_le_bytes());
                }
                self.inner.add_tensor(name, dims, GGML_TYPE_BF16, bytes);
                Ok(())
            }
            other => Err(PyValueError::new_err(format!(
                "add_dense_tensor supports F32/BF16, got {:?}",
                other
            ))),
        }
    }

    fn finish_bytes<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        PyBytes::new(py, &self.inner.finish_bytes())
    }

    fn save(&self, path: &str) -> PyResult<()> {
        self.inner.save(path).map_err(io_err)
    }
}

/// Owned parsed GGUF v3 file snapshot backed by `synop_io::GgufFile`.
#[pyclass(name = "GgufFile")]
pub struct PyGgufFile {
    version: u32,
    data_section_offset: usize,
    metadata: HashMap<String, GgufMetaValue>,
    tensors: Vec<GgufTensorInfo>,
    raw: Vec<u8>,
}

impl PyGgufFile {
    fn from_bytes(raw: Vec<u8>) -> PyResult<Self> {
        let parsed = GgufFile::parse(&raw).map_err(io_err)?;
        let version = parsed.version;
        let data_section_offset = parsed.data_section_offset;
        let metadata = parsed.metadata;
        let tensors = parsed.tensors;
        Ok(Self {
            version,
            data_section_offset,
            metadata,
            tensors,
            raw,
        })
    }
}

#[pymethods]
impl PyGgufFile {
    #[staticmethod]
    fn parse(raw: &[u8]) -> PyResult<Self> {
        Self::from_bytes(raw.to_vec())
    }

    #[staticmethod]
    fn load(path: &str) -> PyResult<Self> {
        let raw = std::fs::read(path).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Self::from_bytes(raw)
    }

    #[getter]
    fn version(&self) -> u32 {
        self.version
    }

    #[getter]
    fn data_section_offset(&self) -> usize {
        self.data_section_offset
    }

    fn tensor_names(&self) -> Vec<String> {
        self.tensors.iter().map(|t| t.name.clone()).collect()
    }

    fn tensors(&self) -> Vec<PyGgufTensorInfo> {
        self.tensors
            .iter()
            .cloned()
            .map(|inner| PyGgufTensorInfo { inner })
            .collect()
    }

    fn tensor_info(&self, name: &str) -> Option<PyGgufTensorInfo> {
        self.tensors
            .iter()
            .find(|t| t.name == name)
            .cloned()
            .map(|inner| PyGgufTensorInfo { inner })
    }

    fn tensor_bytes<'py>(&self, py: Python<'py>, name: &str) -> Option<Bound<'py, PyBytes>> {
        let info = self.tensors.iter().find(|t| t.name == name)?;
        let start = self.data_section_offset + (info.offset as usize);
        let end = start + info.byte_len;
        let slice = self.raw.get(start..end)?;
        Some(PyBytes::new(py, slice))
    }

    fn metadata<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let d = PyDict::new(py);
        for (k, v) in &self.metadata {
            match v {
                GgufMetaValue::U32(x) => d.set_item(k, *x)?,
                GgufMetaValue::I32(x) => d.set_item(k, *x)?,
                GgufMetaValue::U64(x) => d.set_item(k, *x)?,
                GgufMetaValue::F32(x) => d.set_item(k, *x)?,
                GgufMetaValue::Bool(b) => d.set_item(k, *b)?,
                GgufMetaValue::String(s) => d.set_item(k, s.as_str())?,
                GgufMetaValue::OtherSkipped => d.set_item(k, py.None())?,
            }
        }
        Ok(d)
    }

    fn __repr__(&self) -> String {
        format!(
            "GgufFile(version={}, tensors={}, metadata_keys={})",
            self.version,
            self.tensors.len(),
            self.metadata.len()
        )
    }
}

#[pyfunction]
#[pyo3(signature = (dataset_len, sampler="sequential", seed=42, epoch=0, world_size=1, rank=0, shuffle=true, drop_last=false))]
#[allow(clippy::too_many_arguments)]
fn build_sample_indices(
    dataset_len: usize,
    sampler: &str,
    seed: u64,
    epoch: u64,
    world_size: usize,
    rank: usize,
    shuffle: bool,
    drop_last: bool,
) -> PyResult<Vec<usize>> {
    let sk = match sampler.to_ascii_lowercase().as_str() {
        "sequential" => SamplerKind::Sequential,
        "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle { seed, epoch },
        "distributed" | "distributed_shard" => SamplerKind::DistributedShard {
            world_size,
            rank,
            seed,
            epoch,
            shuffle,
            drop_last,
        },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown sampler '{other}' (expected sequential/philox_shuffle/distributed_shard)"
            )))
        }
    };
    Ok(rust_build_sample_indices(dataset_len, sk))
}

#[pyfunction]
#[pyo3(signature = (dataset_len, batch_size=32, num_workers=2, drop_last=false, sampler="sequential", seed=42, epoch=0))]
#[allow(clippy::too_many_arguments)]
fn parallel_batch_indices(
    dataset_len: usize,
    batch_size: usize,
    num_workers: usize,
    drop_last: bool,
    sampler: &str,
    seed: u64,
    epoch: u64,
) -> PyResult<Vec<Vec<usize>>> {
    let sk = match sampler.to_ascii_lowercase().as_str() {
        "sequential" => SamplerKind::Sequential,
        "philox" | "shuffle" | "philox_shuffle" => SamplerKind::PhiloxShuffle { seed, epoch },
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown sampler '{other}' (expected sequential/philox_shuffle)"
            )))
        }
    };
    let ds = std::sync::Arc::new(VecDataset::new((0..dataset_len).collect::<Vec<usize>>()));
    let cfg = DataLoaderConfig {
        batch_size,
        num_workers,
        prefetch_factor: 2,
        drop_last,
        sampler: sk,
    };
    let loader = ParallelDataLoader::new(ds, |items| items, cfg);
    Ok(loader.iter().collect())
}

/// Zero-copy OS memory-mapped file reader backed by `synop_io::MmapFile`.
#[pyclass(name = "MmapFile")]
pub struct PyMmapFile {
    inner: MmapFile,
}

#[pymethods]
impl PyMmapFile {
    #[staticmethod]
    fn open(path: &str) -> PyResult<Self> {
        let inner = MmapFile::open(path).map_err(|e| PyIOError::new_err(e.to_string()))?;
        Ok(Self { inner })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn len(&self) -> usize {
        self.inner.len()
    }

    #[getter]
    fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    #[pyo3(signature = (offset=0, length=None))]
    fn read_bytes<'py>(
        &self,
        py: Python<'py>,
        offset: usize,
        length: Option<usize>,
    ) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = self.inner.as_bytes();
        if offset > bytes.len() {
            return Err(PyValueError::new_err("offset out of bounds"));
        }
        let end = match length {
            Some(l) => offset.saturating_add(l).min(bytes.len()),
            None => bytes.len(),
        };
        Ok(PyBytes::new(py, &bytes[offset..end]))
    }
}

#[pyfunction]
#[pyo3(signature = (values, scale=1.0, offset=0.0, batch_size=4, num_workers=2))]
fn map_parallel_batches(
    values: Vec<f32>,
    scale: f32,
    offset: f32,
    batch_size: usize,
    num_workers: usize,
) -> Vec<Vec<f32>> {
    let base = VecDataset::new(values);
    let mapped = std::sync::Arc::new(MapDataset::new(base, move |_idx, v| v * scale + offset));
    let cfg = DataLoaderConfig {
        batch_size: batch_size.max(1),
        num_workers: num_workers.max(1),
        prefetch_factor: 2,
        drop_last: false,
        sampler: SamplerKind::Sequential,
    };
    let loader = ParallelDataLoader::new(mapped, |items| items, cfg);
    let iter: synop_io::ParallelDataLoaderIter<Vec<f32>> = loader.iter();
    let _: Option<synop_io::IoResult<()>> = None;
    iter.collect()
}

pub fn register_io_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "io")?;
    m.add("GGML_TYPE_F32", GGML_TYPE_F32)?;
    m.add("GGML_TYPE_F16", GGML_TYPE_F16)?;
    m.add("GGML_TYPE_BF16", GGML_TYPE_BF16)?;
    m.add("GGML_TYPE_Q4_0", GGML_TYPE_Q4_0)?;
    m.add("GGML_TYPE_Q8_0", GGML_TYPE_Q8_0)?;
    m.add("GGML_TYPE_Q4_K", GGML_TYPE_Q4_K)?;
    m.add("GGML_TYPE_Q5_K", GGML_TYPE_Q5_K)?;
    m.add("GGML_TYPE_Q6_K", GGML_TYPE_Q6_K)?;
    m.add("GGML_TYPE_IQ2_XXS", GGML_TYPE_IQ2_XXS)?;

    m.add_class::<PyGgufTensorInfo>()?;
    m.add_class::<PyGgufWriter>()?;
    m.add_class::<PyGgufFile>()?;
    m.add_class::<PyMmapFile>()?;

    m.add_function(wrap_pyfunction!(serialize_safetensors, &m)?)?;
    m.add_function(wrap_pyfunction!(deserialize_safetensors, &m)?)?;
    m.add_function(wrap_pyfunction!(save_safetensors, &m)?)?;
    m.add_function(wrap_pyfunction!(load_safetensors, &m)?)?;
    m.add_function(wrap_pyfunction!(ggml_type_to_storage_format, &m)?)?;
    m.add_function(wrap_pyfunction!(ggml_tensor_byte_len, &m)?)?;
    m.add_function(wrap_pyfunction!(build_sample_indices, &m)?)?;
    m.add_function(wrap_pyfunction!(parallel_batch_indices, &m)?)?;
    m.add_function(wrap_pyfunction!(map_parallel_batches, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
