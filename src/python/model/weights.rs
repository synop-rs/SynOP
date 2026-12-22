//! Submodule `model::weights` (split verbatim from `model.rs`).

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_compute::DenseTensor;
use synop_model::{
    AdapterBank,
    AdapterId,
    AdapterKind,
    AdapterLayerWeights,
    AdapterSlot,
    AelifNeuromorphicRecipe,
    AliasGroupVerifier,
    Blake2b256,
    BoundModelRuntime,
    CausalGqaDecoderRecipe,
    ConformerAudioRecipe,
    ConvNeXtVisionRecipe,
    DeepSeekMlaRecipe,
    DeepSeekV4Recipe,
    DiffusionFlowDiTRecipe,
    DiffusionGemmaRecipe,
    Fno2dPdeRecipe,
    GaussianSplatting3dRecipe,
    GgufWeightSource,
    GraphTransformerGpsRecipe,
    HNetRecipe,
    HybridSsmRecipe,
    InstantNgpNerfRecipe,
    JsonValue,
    KimiK3Recipe,
    LLaDARecipe,
    LinearAttentionHybridRecipe,
    LoopedTransformerRecipe,
    MiniMaxM4Msa2Recipe,
    ModelArchitectureRecipe,
    MultilingualEncDecRecipe,
    MultilingualEncoderRecipe,
    MultimodalVlmRecipe,
    NemotronLatentMoeRecipe,
    ParamTransform,
    PathGlobMatcher,
    PhysicalVlaRecipe,
    Qwen4FrontierRecipe,
    RaonHelmertMhcRecipe,
    RnntConformerAsrRecipe,
    SafetensorsWeightSource,
    ScopedAdapterOverlay,
    ShardedWeightManifest,
    SpikformerRecipe,
    TiDARRecipe,
    TttTitansRecipe,
    WeightBank,
    WeightKeyMapper,
    WeightKeyRule,
    WeightSource,
    WorldModelRecipe,
};

use crate::python::{PyTensor, cpu_ctx};

use super::{PyAdapterLayerWeights, PyBuiltArchitecture, model_err, parse_net_role};

#[pyfunction]
#[pyo3(signature = (data, personalization=None))]
pub(super) fn blake2b_256<'py>(
    py: Python<'py>,
    data: &[u8],
    personalization: Option<&[u8]>,
) -> PyResult<Bound<'py, PyBytes>> {
    let mut h = if let Some(p) = personalization {
        if p.len() != 16 {
            return Err(PyValueError::new_err(
                "personalization must be exactly 16 bytes",
            ));
        }
        let mut arr = [0u8; 16];
        arr.copy_from_slice(p);
        Blake2b256::with_personalization(Some(&arr))
    } else {
        Blake2b256::new()
    };
    h.update(data);
    Ok(PyBytes::new(py, &h.finalize()))
}

#[pyclass(name = "PathGlobMatcher", frozen)]
pub struct PyPathGlobMatcher {
    inner: PathGlobMatcher,
}

#[pymethods]
impl PyPathGlobMatcher {
    #[new]
    fn new(pattern: &str) -> PyResult<Self> {
        Ok(Self { inner: PathGlobMatcher::compile(pattern).map_err(model_err)? })
    }

    #[getter]
    fn pattern(&self) -> &str { self.inner.pattern() }

    fn matches(&self, path: &str) -> bool { self.inner.matches(path) }
}

#[pyclass(name = "ParamTransform")]
pub struct PyParamTransform {
    inner: ParamTransform,
}

#[pymethods]
impl PyParamTransform {
    #[staticmethod]
    #[pyo3(signature = (magnitude_g, dim=0, eps=1e-12))]
    fn weight_norm(magnitude_g: &PyTensor, dim: i8, eps: f32) -> Self {
        Self {
            inner: ParamTransform::WeightNorm {
                dim,
                eps,
                magnitude_g: magnitude_g.inner.clone(),
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (u_vec, power_iterations=1, eps=1e-12))]
    fn spectral_norm(u_vec: &PyTensor, power_iterations: u8, eps: f32) -> Self {
        Self {
            inner: ParamTransform::SpectralNorm {
                power_iterations,
                eps,
                u_vec: u_vec.inner.clone(),
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (mask_2_4, inner_axis=1))]
    fn semi_structured_2to4(mask_2_4: &PyTensor, inner_axis: u8) -> Self {
        Self {
            inner: ParamTransform::SemiStructured2To4 {
                mask_2_4: mask_2_4.inner.clone(),
                inner_axis,
            },
        }
    }

    #[staticmethod]
    #[pyo3(signature = (scale, shift=None, axis=0))]
    fn scale_shift(scale: &PyTensor, shift: Option<&PyTensor>, axis: i8) -> Self {
        Self {
            inner: ParamTransform::ScaleShift {
                scale: scale.inner.clone(),
                shift: shift.map(|s| s.inner.clone()),
                axis,
            },
        }
    }

    fn apply(&self, weight: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.apply(&ctx, &weight.inner).map_err(model_err)?,
        })
    }
}

#[pyclass(name = "WeightKeyMapper")]
pub struct PyWeightKeyMapper {
    inner: WeightKeyMapper,
}

#[pymethods]
impl PyWeightKeyMapper {
    #[new]
    fn new() -> Self {
        Self { inner: WeightKeyMapper::new() }
    }

    fn add_exact(&mut self, hf_key: String, synop_key: String) {
        self.inner.add_exact(hf_key, synop_key);
    }

    fn add_prefix(&mut self, hf_prefix: String, synop_prefix: String) {
        self.inner.add_prefix(hf_prefix, synop_prefix);
    }

    #[getter]
    fn rule_count(&self) -> usize {
        let rules: &[WeightKeyRule] = self.inner.rules();
        rules.len()
    }

    fn map_hf_to_synop(&self, hf_key: &str) -> Option<String> {
        self.inner.map_hf_to_synop(hf_key)
    }

    fn map_synop_to_hf(&self, synop_key: &str) -> Option<String> {
        self.inner.map_synop_to_hf(synop_key)
    }

    fn remap_hf_keys(&self, hf_keys: Vec<String>) -> BTreeMap<String, String> {
        let refs: Vec<&str> = hf_keys.iter().map(|s| s.as_str()).collect();
        self.inner.remap_hf_keys(&refs)
    }
}

#[pyclass(name = "ShardedWeightManifest", frozen)]
pub struct PyShardedWeightManifest {
    inner: ShardedWeightManifest,
}

#[pymethods]
impl PyShardedWeightManifest {
    #[new]
    fn new(
        format_family: String,
        shard_paths: Vec<String>,
        shard_byte_sizes: Vec<u64>,
        shard_digests: Vec<Vec<u8>>,
    ) -> PyResult<Self> {
        let mut digests = Vec::with_capacity(shard_digests.len());
        for d in shard_digests {
            if d.len() != 32 {
                return Err(PyValueError::new_err("each shard digest must be 32 bytes"));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(&d);
            digests.push(arr);
        }
        let path_refs: Vec<&str> = shard_paths.iter().map(|s| s.as_str()).collect();
        let inner = ShardedWeightManifest::new(
            format_family,
            &path_refs,
            shard_byte_sizes,
            digests,
            Vec::new(),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn shard_count(&self) -> usize { self.inner.shard_rel_paths().len() }

    #[getter]
    fn manifest_fingerprint(&self) -> u64 { self.inner.manifest_fingerprint() }
}

#[pyclass(name = "WeightBank")]
pub struct PyWeightBank {
    pub(crate) inner: Arc<WeightBank>,
}

#[pymethods]
impl PyWeightBank {
    #[getter]
    fn total_physical_bytes(&self) -> u64 {
        self.inner.total_physical_bytes()
    }

    #[getter]
    fn epoch(&self) -> u64 {
        self.inner.epoch()
    }

    fn verify_complete(&self) -> PyResult<bool> {
        self.inner.verify_complete().map_err(model_err)?;
        let slots: Vec<Option<DenseTensor>> = self
            .inner
            .registry()
            .path_registry()
            .params()
            .iter()
            .map(|p| self.inner.get(p.id).cloned())
            .collect();
        AliasGroupVerifier::verify_all_groups(self.inner.registry(), &slots).map_err(model_err)?;
        Ok(true)
    }
}

#[pyclass(name = "AdapterBank")]
pub struct PyAdapterBank {
    pub(crate) inner: Arc<AdapterBank>,
}

#[pymethods]
impl PyAdapterBank {
    #[getter]
    fn adapter_count(&self) -> usize {
        self.inner.load_snapshot().adapter_count()
    }

    #[pyo3(signature = (adapter_id, name, role, layers, kind="lora"))]
    fn register_adapter(
        &self,
        adapter_id: u32,
        name: String,
        role: &str,
        layers: Vec<PyRef<'_, PyAdapterLayerWeights>>,
        kind: &str,
    ) -> PyResult<u64> {
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| PyValueError::new_err("adapter_id must be > 0"))?;
        let r = parse_net_role(role)?;
        let ak = match kind.to_ascii_lowercase().as_str() {
            "lora" => AdapterKind::LoRa,
            "dora" => AdapterKind::DoRa,
            "steering" => AdapterKind::Steering,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown AdapterKind '{other}' (expected lora/dora/steering)"
                )))
            }
        };
        let lvec: Vec<AdapterLayerWeights> = layers.iter().map(|l| l.inner.clone()).collect();
        let slot = AdapterSlot::new(aid, name, ak, r, lvec).map_err(model_err)?;
        self.inner.register_adapter(slot).map_err(model_err)
    }

    #[pyo3(signature = (adapter_id=None))]
    fn swap_active_adapter(&self, adapter_id: Option<u32>) -> PyResult<u64> {
        let aid = match adapter_id {
            Some(v) => Some(
                AdapterId::new(v)
                    .ok_or_else(|| PyValueError::new_err("adapter_id must be > 0"))?,
            ),
            None => None,
        };
        let _scoped: ScopedAdapterOverlay = self.inner.scoped_overlay(aid).map_err(model_err)?;
        self.inner.swap_active_adapter(aid).map_err(model_err)
    }

    fn unload_adapter(&self, adapter_id: u32) -> PyResult<u64> {
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| PyValueError::new_err("adapter_id must be > 0"))?;
        self.inner.unload_adapter(aid).map_err(model_err)
    }
}

#[pyclass(name = "BoundModelRuntime")]
pub struct PyBoundModelRuntime {
    pub(crate) inner: Arc<BoundModelRuntime>,
}

#[pymethods]
impl PyBoundModelRuntime {
    #[getter]
    fn model_id(&self) -> String {
        self.inner.instance().card().model_id.to_string()
    }

    #[getter]
    fn adapter_count(&self) -> usize {
        self.inner.adapter_bank().load_snapshot().adapter_count()
    }
}

#[pyfunction]
pub(super) fn inspect_weight_source_bytes<'py>(
    py: Python<'py>,
    arch: &PyBuiltArchitecture,
    format: &str,
    raw: &[u8],
) -> PyResult<Bound<'py, PyDict>> {
    let ctx = cpu_ctx()?;
    let reg = arch.inner.instance.registry();
    let d = PyDict::new(py);
    match format.to_ascii_lowercase().as_str() {
        "safetensors" => {
            let src = SafetensorsWeightSource::from_bytes(reg, "mem.safetensors", raw, &ctx)
                .map_err(model_err)?;
            d.set_item("format_family", src.manifest().format_family())?;
            d.set_item("total_bytes", src.manifest().total_bytes())?;
            d.set_item("entry_count", src.manifest().entries().len())?;
        }
        "gguf" => {
            let src = GgufWeightSource::from_bytes(reg, "mem.gguf", raw).map_err(model_err)?;
            d.set_item("format_family", src.manifest().format_family())?;
            d.set_item("total_bytes", src.manifest().total_bytes())?;
            d.set_item("entry_count", src.manifest().entries().len())?;
        }
        other => {
            return Err(PyValueError::new_err(format!(
                "unknown weight source format '{other}' (expected safetensors/gguf)"
            )))
        }
    }
    Ok(d)
}

#[pyfunction]
pub(super) fn parse_json_kind(json_str: &str) -> PyResult<&'static str> {
    let v = JsonValue::parse(json_str).map_err(model_err)?;
    Ok(match v {
        JsonValue::Null => "null",
        JsonValue::Bool(_) => "bool",
        JsonValue::Number(_) => "number",
        JsonValue::String(_) => "string",
        JsonValue::Array(_) => "array",
        JsonValue::Object(_) => "object",
    })
}

#[pyfunction]
pub(super) fn list_builtin_recipe_specs<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
    let recipes: Vec<&dyn ModelArchitectureRecipe> = vec![
        &CausalGqaDecoderRecipe,
        &DeepSeekMlaRecipe,
        &DeepSeekV4Recipe,
        &Qwen4FrontierRecipe,
        &KimiK3Recipe,
        &MiniMaxM4Msa2Recipe,
        &NemotronLatentMoeRecipe,
        &RaonHelmertMhcRecipe,
        &HybridSsmRecipe,
        &LinearAttentionHybridRecipe,
        &LoopedTransformerRecipe,
        &TttTitansRecipe,
        &HNetRecipe,
        &LLaDARecipe,
        &TiDARRecipe,
        &DiffusionGemmaRecipe,
        &DiffusionFlowDiTRecipe,
        &MultimodalVlmRecipe,
        &MultilingualEncoderRecipe,
        &MultilingualEncDecRecipe,
        &ConvNeXtVisionRecipe,
        &ConformerAudioRecipe,
        &RnntConformerAsrRecipe,
        &GaussianSplatting3dRecipe,
        &InstantNgpNerfRecipe,
        &GraphTransformerGpsRecipe,
        &Fno2dPdeRecipe,
        &SpikformerRecipe,
        &AelifNeuromorphicRecipe,
        &PhysicalVlaRecipe,
        &WorldModelRecipe,
    ];
    let mut out = Vec::with_capacity(recipes.len());
    for r in recipes {
        let d = PyDict::new(py);
        d.set_item("family_name", r.family_name())?;
        d.set_item("supported_model_types", r.supported_model_types().to_vec())?;
        out.push(d);
    }
    Ok(out)
}
