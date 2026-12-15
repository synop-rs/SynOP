//! Layer 4 (`synop-model`) PyO3 bindings exposed as `synop._core.model`:
//! - Universal HF config & 31-family `ArchitectureRegistry` (`HfConfig`, `BuiltArchitecture`)
//! - Pure-Rust multilingual `Tokenizer` (Byte-Level BPE / SentencePiece Unigram / WordPiece)
//! - Multimodal `ModalityHash` (BLAKE2b-256), GATE-07 FP32 checks, and `ActionSafetyBounds`
//! - Precision SSOT (`PrecisionScope` derived from Layer 0 `AccumulationPolicyTable`)

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

use synop_compute::DenseTensor;
use synop_model::{
    gpt2_byte_to_unicode as rust_gpt2_byte_to_unicode, ActionSafetyBounds, AdapterBank, AdapterId,
    AdapterKind, AdapterLayerWeights, AdapterOverlayBinding, AdapterSlot, AdapterSlotId,
    AdapterWeightSpec, AelifNeuromorphicRecipe, AliasGroupId, AliasGroupVerifier,
    ArchitectureRegistry, AttnDescaleGranularity, Blake2b256, BoundModelRuntime, BoundWeightView,
    BuiltArchitecture, ByteLevelBpeTokenizer, CalibrationStatsSlot, CausalGqaDecoderRecipe,
    ConformerAudioRecipe, ControlWindowSlot, ConvNeXtVisionRecipe, DeepSeekMlaRecipe,
    DeepSeekV4Recipe, DenoisingTrajectorySlot, DenseF32ModalityCodec, DiffusionFlowDiTRecipe,
    DiffusionGemmaRecipe, DiscreteDiffusionStateSlot, EncodedModalityBatch,
    EncoderProjectorBridge, Fno2dPdeRecipe, FrontierCompositeLayer, FrontierCompositeStack,
    GaussianSplatting3dRecipe, GgufWeightSource, GraphTransformerGpsRecipe, HNetRecipe, HfConfig,
    HybridSsmRecipe, InstantNgpNerfRecipe, JsonValue, KimiK3Recipe, KvCachePrecisionSpec,
    KvCacheStateRef, LLaDARecipe, LinearAttentionHybridRecipe, LoopedTransformerRecipe,
    MiniMaxM4Msa2Recipe, ModalityCodecRegistry, ModalityHash, ModalityId, ModalityInputCodec,
    ModalityKind, ModalityOutputCodec, ModalityPayload, ModalityRouter, ModalitySpanHeader,
    ModelArchFamily, ModelArchitectureRecipe, ModelCard, ModelConfig, ModelError, ModelExecutor,
    ModelGraphBuilder, ModelInstance, ModelResult, ModelRoleCapabilities, ModelRuntime,
    ModelStateContainer, ModelStateSlot, ModelStateSlotKind, MultilingualEncDecRecipe,
    MultilingualEncoderRecipe, MultimodalVlmRecipe, NemotronLatentMoeRecipe, NetRegistry, NetRole,
    ParamDescriptor, ParamOverlayResolver, ParamPathId, ParamTransform, ParamTransformOp,
    PathGlobMatcher, PathPrecisionEntry, PathRegistry, PhysicalVlaRecipe, PortEdgeBinding,
    PrecisionMapManager, PrecisionRule, PrecisionScope, PrecisionUpdateReceipt, QatStePolicy,
    QuantFeedbackReport, QuantRecipePreset, QuantizedMemoryWeightSource, Qwen4FrontierRecipe,
    RaonHelmertMhcRecipe, RnntConformerAsrRecipe, RuntimeStatePayload, SafetensorsWeightSource,
    ScalingType, ScopedAdapterOverlay, ShardedWeightManifest, SpecialTokenIds, SpikformerRecipe,
    SpikingStateSlot, StateBank, StateBranchId, StateEpochStamp, StateForkPolicy, StateSlotId,
    StateSlotKey, SubnetDescriptor, SurrogateKind, TiDARRecipe, TokenizerBackend, TokenizerLoader,
    TokenizerRegistry, TopologyEdge, TttTitansRecipe, UnigramTokenizer, WeightBank,
    WeightBufferBinder, WeightBufferView, WeightKeyMapper, WeightKeyRule, WeightShardEntry,
    WeightSource, WeightSourceLoader, WeightSourceRegistry, WordPieceTokenizer, WorldLatentSlot,
    WorldModelRecipe,
};
use synop_nn::TensorPacket;

use super::foundation::{PyDType, PyStorageFormat};
use super::{cpu_ctx, PyTensor};

fn model_err(e: ModelError) -> PyErr {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::Fp32CoordPinViolation { .. } => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn parse_net_role(name: &str) -> PyResult<NetRole> {
    match name.to_ascii_lowercase().as_str() {
        "backbone" => Ok(NetRole::BACKBONE),
        "vision_encoder" => Ok(NetRole::VISION_ENCODER),
        "audio_encoder" => Ok(NetRole::AUDIO_ENCODER),
        "point_cloud_encoder" => Ok(NetRole::POINT_CLOUD_ENCODER),
        "molecular_encoder" => Ok(NetRole::MOLECULAR_ENCODER),
        "spike_encoder" => Ok(NetRole::SPIKE_ENCODER),
        "projector" => Ok(NetRole::PROJECTOR),
        "lm_head" => Ok(NetRole::LM_HEAD),
        "draft" => Ok(NetRole::DRAFT),
        "policy" => Ok(NetRole::POLICY),
        "ref_policy" => Ok(NetRole::REF_POLICY),
        "critic" => Ok(NetRole::CRITIC),
        "reward_head" => Ok(NetRole::REWARD_HEAD),
        "vae_encoder" => Ok(NetRole::VAE_ENCODER),
        "vae_decoder" => Ok(NetRole::VAE_DECODER),
        "diffusion_unet" => Ok(NetRole::DIFFUSION_UNET),
        "text_encoder" => Ok(NetRole::TEXT_ENCODER),
        other => Err(PyValueError::new_err(format!("unknown NetRole '{other}'"))),
    }
}

fn parse_quant_preset(name: &str) -> PyResult<QuantRecipePreset> {
    match name.to_ascii_lowercase().as_str() {
        "fp32" | "fp32_strict" => Ok(QuantRecipePreset::Fp32Strict),
        "bf16" | "mixed_bf16" => Ok(QuantRecipePreset::MixedBf16),
        "fp16" | "mixed_fp16" => Ok(QuantRecipePreset::MixedFp16),
        "fp8_delayed" | "fp8_delayed_e4m3" => Ok(QuantRecipePreset::Fp8DelayedE4M3),
        "fp8_blockwise" | "fp8_blockwise_1x128" => Ok(QuantRecipePreset::Fp8Blockwise1x128),
        "mxfp8" | "ocp_mxfp8_e4m3" => Ok(QuantRecipePreset::OcpMxfp8E4M3),
        "mxfp4" | "ocp_mxfp4_e2m1" => Ok(QuantRecipePreset::OcpMxfp4E2M1),
        "nvfp4" | "nvfp4_two_level" => Ok(QuantRecipePreset::Nvfp4TwoLevel),
        "gguf_q4_k" | "gguf_q4_k_weight_only" => Ok(QuantRecipePreset::GgufQ4KWeightOnly),
        "gguf_q8_0" | "gguf_q8_0_weight_only" => Ok(QuantRecipePreset::GgufQ8_0WeightOnly),
        "awq_int4" | "awq_int4_group128" => Ok(QuantRecipePreset::AwqInt4Group128),
        "gptq_int4" | "gptq_int4_group128" => Ok(QuantRecipePreset::GptqInt4Group128),
        "nf4" | "nf4_double_quant" => Ok(QuantRecipePreset::Nf4DoubleQuant),
        "bitnet158" | "bitnet_158_ternary" => Ok(QuantRecipePreset::BitNet158Ternary),
        other => Err(PyValueError::new_err(format!(
            "unknown QuantRecipePreset '{other}'"
        ))),
    }
}

fn parse_modality_kind(name: &str) -> PyResult<ModalityKind> {
    match name.to_ascii_lowercase().as_str() {
        "text" | "text_token" => Ok(ModalityKind::TextToken),
        "vision" | "vision_patch_video" => Ok(ModalityKind::VisionPatchVideo),
        "audio" | "audio_spectral" => Ok(ModalityKind::AudioSpectral),
        "point_cloud" | "point_cloud_voxel_3d" => Ok(ModalityKind::PointCloudVoxel3d),
        "molecular" | "molecular_graph_e3" => Ok(ModalityKind::MolecularGraphE3),
        "spike" | "spike_aer_stream" => Ok(ModalityKind::SpikeAerStream),
        "proprioception" => Ok(ModalityKind::Proprioception),
        "action_chunk" => Ok(ModalityKind::ActionChunk),
        "tactile_force" => Ok(ModalityKind::TactileForce),
        "depth_rgbd" => Ok(ModalityKind::DepthRgbd),
        "camera_pose_se3" => Ok(ModalityKind::CameraPoseSe3),
        "gaussian_splat_3d" => Ok(ModalityKind::GaussianSplat3d),
        "spatial_field_pde" => Ok(ModalityKind::SpatialFieldPde),
        "custom" | "custom_modality" => Ok(ModalityKind::Custom),
        other => Err(PyValueError::new_err(format!(
            "unknown ModalityKind '{other}'"
        ))),
    }
}

// ============================================================================
// HuggingFace Config & 31-Family Architecture Registry
// ============================================================================

#[pyclass(name = "HfConfig", frozen)]
#[derive(Clone)]
pub struct PyHfConfig {
    inner: HfConfig,
}

#[pymethods]
impl PyHfConfig {
    #[staticmethod]
    fn from_json_str(json: &str) -> PyResult<Self> {
        let inner = HfConfig::from_json_str(json).map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn model_type(&self) -> &str {
        &self.inner.model_type
    }
    #[getter]
    fn architectures(&self) -> Vec<String> {
        self.inner.architectures.clone()
    }
    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size
    }
    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }
    #[getter]
    fn intermediate_size(&self) -> usize {
        self.inner.intermediate_size
    }
    #[getter]
    fn num_hidden_layers(&self) -> usize {
        self.inner.num_hidden_layers
    }
    #[getter]
    fn num_attention_heads(&self) -> usize {
        self.inner.num_attention_heads
    }
    #[getter]
    fn num_key_value_heads(&self) -> usize {
        self.inner.num_key_value_heads
    }
    #[getter]
    fn rope_theta(&self) -> f32 {
        self.inner.rope_theta
    }
    #[getter]
    fn rms_norm_eps(&self) -> f32 {
        self.inner.rms_norm_eps
    }

    fn __repr__(&self) -> String {
        format!(
            "HfConfig(model_type='{}', hidden_size={}, layers={}, heads={})",
            self.inner.model_type,
            self.inner.hidden_size,
            self.inner.num_hidden_layers,
            self.inner.num_attention_heads
        )
    }
}

#[pyclass(name = "BuiltArchitecture")]
pub struct PyBuiltArchitecture {
    inner: BuiltArchitecture,
}

#[pymethods]
impl PyBuiltArchitecture {
    #[getter]
    fn family_name(&self) -> &'static str {
        self.inner.family_name
    }

    #[getter]
    fn model_type(&self) -> &str {
        &self.inner.model_type
    }

    #[getter]
    fn param_count(&self) -> usize {
        self.inner.instance.unified_paths().len()
    }

    #[getter]
    fn subnet_count(&self) -> usize {
        self.inner.instance.registry().subnets().len()
    }

    fn map_hf_key(&self, hf_key: &str) -> Option<String> {
        self.inner.key_mapper.map_hf_to_synop(hf_key)
    }

    fn param_paths(&self) -> Vec<String> {
        self.inner
            .instance
            .unified_paths()
            .params()
            .iter()
            .map(|p| p.local_path.to_string())
            .collect()
    }

    /// Runs a live forward pass through the built multi-subnet architecture starting at `entry_role`.
    #[pyo3(signature = (x, entry_role="backbone"))]
    fn forward(&self, x: &PyTensor, entry_role: &str) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let role = parse_net_role(entry_role)?;
        let mut init = BTreeMap::new();
        init.insert(role, TensorPacket::single(TensorPacket::PORT_INPUT, x.inner.clone()));
        let outs = ModelExecutor::forward_dag_ports_for_adapter(
            &self.inner.instance,
            &ctx,
            &init,
            None,
        )
        .map_err(model_err)?;
        let pkt = outs
            .get(&NetRole::LM_HEAD)
            .or_else(|| outs.values().last())
            .ok_or_else(|| PyRuntimeError::new_err("forward_dag produced no output packets"))?;
        let t = pkt
            .get(TensorPacket::PORT_OUTPUT)
            .or_else(|| pkt.iter().next().map(|(_, v)| v))
            .ok_or_else(|| PyRuntimeError::new_err("output packet has no tensors"))?;
        Ok(PyTensor { inner: t.clone() })
    }

    /// Builds a Layer 4 `PrecisionMapManager` using one of the 14 `QuantRecipePreset`s
    /// (with automatic GATE-07 FP32 coordinate pinning).
    #[pyo3(signature = (preset="mixed_bf16"))]
    fn precision_manager(&self, preset: &str) -> PyResult<PyPrecisionMapManager> {
        let p = parse_quant_preset(preset)?;
        let reg = Arc::clone(self.inner.instance.registry());
        let mut defaults = BTreeMap::new();
        for sub in reg.subnets() {
            let entry = p.into_entry(sub.role, None, None, None).map_err(model_err)?;
            defaults.insert(sub.role, entry);
        }
        let mgr = PrecisionMapManager::new(reg, defaults, Vec::new()).map_err(model_err)?;
        Ok(PyPrecisionMapManager { inner: mgr })
    }

    /// Returns the architecture's Layer 4 `ModelCard` metadata dictionary.
    fn card<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let c: &ModelCard = self.inner.instance.card();
        let cfg: &ModelConfig = self.inner.instance.config();
        let fam: ModelArchFamily = c.arch_family;
        let d = PyDict::new(py);
        d.set_item("model_id", c.model_id.as_ref())?;
        d.set_item("arch_family", format!("{fam:?}"))?;
        d.set_item("parameter_count_total", c.parameter_count_total)?;
        d.set_item("parameter_count_tied_unique", c.parameter_count_tied_unique)?;
        d.set_item("vocab_size", c.vocab_size)?;
        d.set_item("max_context_len", c.max_context_len)?;
        d.set_item("topology_fingerprint", c.topology_fingerprint)?;
        d.set_item("runtime_slot_count", c.runtime_slot_count)?;
        d.set_item("capabilities_bits", cfg.capabilities.0)?;
        Ok(d)
    }

    /// Binds zero-initialized live CPU tensors for all registered parameters into a `WeightBank`.
    fn create_weight_bank(&self) -> PyResult<PyWeightBank> {
        let ctx = cpu_ctx()?;
        let reg: Arc<NetRegistry> = Arc::clone(self.inner.instance.registry());
        let mut pairs = Vec::new();
        for p in reg.path_registry().params() {
            let dims: Vec<i64> = p.shape.iter().map(|&d| d as i64).collect();
            let t = DenseTensor::zeros_f32(&ctx, &dims)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
            pairs.push((p.id, t));
        }
        let binder = WeightBufferBinder::new(reg);
        let bank = binder.bind_batch_tensors(&pairs, Vec::new(), 1).map_err(model_err)?;
        Ok(PyWeightBank {
            inner: Arc::new(bank),
        })
    }

    /// Creates a live `AdapterBank` over a `WeightBank` for multi-LoRA / steering overlays.
    #[pyo3(signature = (weight_bank, max_resident=64))]
    fn create_adapter_bank(
        &self,
        weight_bank: &PyWeightBank,
        max_resident: usize,
    ) -> PyResult<PyAdapterBank> {
        let reg = Arc::clone(self.inner.instance.registry());
        let inner = AdapterBank::new(reg, Arc::clone(&weight_bank.inner), None, max_resident)
            .map_err(model_err)?;
        Ok(PyAdapterBank {
            inner: Arc::new(inner),
        })
    }

    /// Creates a `BoundModelRuntime` combining `ModelInstance` and `AdapterBank` (ready for `ServingEngine`).
    fn create_bound_runtime(&self, adapter_bank: &PyAdapterBank) -> PyResult<PyBoundModelRuntime> {
        let inst: Arc<ModelInstance> = Arc::new(self.inner.instance.clone());
        let rt = BoundModelRuntime::new(inst, Arc::clone(&adapter_bank.inner)).map_err(model_err)?;
        Ok(PyBoundModelRuntime {
            inner: Arc::new(rt),
        })
    }

    /// Creates an empty CoW `ModelStateContainer` bound to this architecture's registry.
    fn state_container(&self) -> PyResult<PyModelStateContainer> {
        let reg = Arc::clone(self.inner.instance.registry());
        let inner = ModelStateContainer::from_entries(reg, Vec::new()).map_err(model_err)?;
        Ok(PyModelStateContainer { inner })
    }

    fn __repr__(&self) -> String {
        format!(
            "BuiltArchitecture(family='{}', model_type='{}', subnets={}, params={})",
            self.inner.family_name,
            self.inner.model_type,
            self.subnet_count(),
            self.param_count()
        )
    }
}

#[pyclass(name = "ArchitectureRegistry")]
pub struct PyArchitectureRegistry {
    inner: ArchitectureRegistry,
}

#[pymethods]
impl PyArchitectureRegistry {
    #[staticmethod]
    fn with_builtins() -> Self {
        Self {
            inner: ArchitectureRegistry::with_builtin_recipes(),
        }
    }

    #[getter]
    fn recipe_count(&self) -> usize {
        self.inner.recipe_count()
    }

    fn supports_model_type(&self, model_type: &str) -> bool {
        let json = format!(r#"{{"model_type":"{model_type}"}}"#);
        HfConfig::from_json_str(&json)
            .ok()
            .and_then(|cfg| self.inner.find_for(&cfg))
            .is_some()
    }

    #[pyo3(signature = (config_json, seed=42))]
    fn build_from_json(&self, config_json: &str, seed: u64) -> PyResult<PyBuiltArchitecture> {
        let ctx = cpu_ctx()?;
        let built = self
            .inner
            .build_from_json(&ctx, config_json, seed)
            .map_err(model_err)?;
        Ok(PyBuiltArchitecture { inner: built })
    }

    #[pyo3(signature = (cfg, seed=42))]
    fn build_from_config(&self, cfg: &PyHfConfig, seed: u64) -> PyResult<PyBuiltArchitecture> {
        let ctx = cpu_ctx()?;
        let built = self
            .inner
            .build_from_config(&ctx, &cfg.inner, seed)
            .map_err(model_err)?;
        Ok(PyBuiltArchitecture { inner: built })
    }
}

// ============================================================================
// Pure-Rust Multilingual Tokenizer (BPE / Unigram / WordPiece)
// ============================================================================

#[pyclass(name = "Tokenizer")]
pub struct PyTokenizer {
    inner: Arc<dyn TokenizerBackend>,
}

#[pymethods]
impl PyTokenizer {
    #[staticmethod]
    fn from_hf_tokenizer_json(json_str: &str) -> PyResult<Self> {
        let inner = TokenizerLoader::from_hf_tokenizer_json(json_str).map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn algorithm_name(&self) -> &'static str {
        self.inner.algorithm_name()
    }

    #[getter]
    fn vocab_size(&self) -> usize {
        self.inner.vocab_size()
    }

    fn token_to_id(&self, token: &str) -> Option<u32> {
        self.inner.token_to_id(token)
    }

    fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id).map(ToString::to_string)
    }

    fn is_special_token(&self, id: u32) -> bool {
        self.inner.is_special_token(id)
    }

    #[pyo3(signature = (text, add_special_tokens=true))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner
            .encode(text, add_special_tokens)
            .map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner
            .decode(&ids, skip_special_tokens)
            .map_err(model_err)
    }

    fn __repr__(&self) -> String {
        format!(
            "Tokenizer(algorithm='{}', vocab_size={})",
            self.inner.algorithm_name(),
            self.inner.vocab_size()
        )
    }
}

// ============================================================================
// ModalityHash (BLAKE2b-256), GATE-07 FP32 Guard, ActionSafetyBounds, PrecisionScope
// ============================================================================

#[pyfunction]
fn modality_requires_fp32_coords(kind: &str) -> PyResult<bool> {
    Ok(parse_modality_kind(kind)?.requires_fp32_coords())
}

#[pyfunction]
fn modality_hash<'py>(
    py: Python<'py>,
    kind: &str,
    codec_id: u32,
    shape: Vec<i64>,
    storage_format: &PyStorageFormat,
    raw_bytes: &[u8],
) -> PyResult<Bound<'py, PyBytes>> {
    let mk = parse_modality_kind(kind)?;
    let h = ModalityHash::from_payload_bytes(mk, codec_id, &shape, storage_format.inner, raw_bytes);
    Ok(PyBytes::new(py, &h.digest))
}

#[pyclass(name = "ActionSafetyBounds")]
pub struct PyActionSafetyBounds {
    inner: ActionSafetyBounds,
}

#[pymethods]
impl PyActionSafetyBounds {
    #[new]
    #[pyo3(signature = (lower, upper, max_abs_delta=None))]
    fn new(lower: Vec<f32>, upper: Vec<f32>, max_abs_delta: Option<f32>) -> PyResult<Self> {
        let inner = ActionSafetyBounds::new(lower, upper, max_abs_delta).map_err(model_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (chunk, prev_action=None))]
    fn clamp_action_chunk(
        &self,
        chunk: &PyTensor,
        prev_action: Option<Vec<f32>>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .clamp_action_chunk(&ctx, &chunk.inner, prev_action.as_deref())
            .map_err(model_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyfunction]
fn precision_scope_from_dtype<'py>(
    py: Python<'py>,
    forward_dtype: &PyDType,
) -> PyResult<Bound<'py, PyDict>> {
    let sc = PrecisionScope::from_layer0_policy(forward_dtype.inner);
    let d = PyDict::new(py);
    d.set_item("forward_dtype", sc.forward_dtype.canonical_name())?;
    d.set_item("backward_dtype", sc.backward_dtype.canonical_name())?;
    d.set_item("accum_dtype", sc.accum_dtype.canonical_name())?;
    d.set_item("norm_accum_dtype", sc.norm_accum_dtype.canonical_name())?;
    d.set_item("softmax_accum_dtype", sc.softmax_accum_dtype.canonical_name())?;
    d.set_item("residual_dtype", sc.residual_dtype.canonical_name())?;
    d.set_item("allow_tf32", sc.allow_tf32)?;
    d.set_item("allow_fp8_gemm", sc.allow_fp8_gemm)?;
    Ok(d)
}

#[pyclass(name = "PrecisionMapManager")]
pub struct PyPrecisionMapManager {
    inner: PrecisionMapManager,
}

#[pymethods]
impl PyPrecisionMapManager {
    #[getter]
    fn guard_epoch(&self) -> u64 {
        self.inner.guard_epoch()
    }

    #[pyo3(signature = (path_index, role="backbone"))]
    fn resolve_path<'py>(
        &self,
        py: Python<'py>,
        path_index: usize,
        role: &str,
    ) -> PyResult<Bound<'py, PyDict>> {
        let pid = ParamPathId::from_dense_index(path_index)
            .ok_or_else(|| PyValueError::new_err("invalid path_index"))?;
        let r = parse_net_role(role)?;
        let e = self.inner.resolve_4domain(r, pid).map_err(model_err)?;
        let d = PyDict::new(py);
        d.set_item("weight_format", PyStorageFormat { inner: e.weight_format })?;
        d.set_item("forward_dtype", e.activation_scope.forward_dtype.canonical_name())?;
        d.set_item("accum_dtype", e.activation_scope.accum_dtype.canonical_name())?;
        d.set_item("fp32_coord_pinned", e.fp32_coord_pinned)?;
        Ok(d)
    }
}

#[pyclass(name = "ModelStateContainer")]
pub struct PyModelStateContainer {
    pub(crate) inner: StateBank,
}

#[pymethods]
impl PyModelStateContainer {
    #[getter]
    fn slot_count(&self) -> usize { self.inner.len() }

    #[getter]
    fn epoch(&self) -> u64 {
        let st: StateEpochStamp = self.inner.stamp();
        st.epoch
    }

    #[getter]
    fn generation(&self) -> u64 {
        self.inner.stamp().generation
    }

    fn advance_epoch(&mut self, expected_epoch: u64) -> PyResult<u64> {
        self.inner.advance_epoch(expected_epoch).map_err(model_err)
    }

    #[pyo3(signature = (role, slot_id, membrane_potential))]
    fn insert_spiking(
        &mut self,
        role: &str,
        slot_id: u32,
        membrane_potential: &PyTensor,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = SpikingStateSlot::new(membrane_potential.inner.clone(), None).map_err(model_err)?;
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::Spiking);
        self.inner
            .insert_slot(key, ModelStateSlot::Spiking(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, latent_z, world_step=0))]
    fn insert_world_latent(
        &mut self,
        role: &str,
        slot_id: u32,
        latent_z: &PyTensor,
        world_step: u64,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = WorldLatentSlot::new(latent_z.inner.clone(), None, None, world_step);
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::WorldLatent);
        self.inner
            .insert_slot(key, ModelStateSlot::WorldLatent(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, obs_window, action_chunk, control_hz=50, tick=0))]
    fn insert_control_window(
        &mut self,
        role: &str,
        slot_id: u32,
        obs_window: &PyTensor,
        action_chunk: &PyTensor,
        control_hz: u32,
        tick: u64,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = ControlWindowSlot::new(
            obs_window.inner.clone(),
            action_chunk.inner.clone(),
            None,
            control_hz,
            tick,
        )
        .map_err(model_err)?;
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::ControlWindow);
        self.inner
            .insert_slot(key, ModelStateSlot::ControlWindow(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, noisy_latent, total_steps=10))]
    fn insert_denoising_trajectory(
        &mut self,
        role: &str,
        slot_id: u32,
        noisy_latent: &PyTensor,
        total_steps: u32,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = DenoisingTrajectorySlot::new(noisy_latent.inner.clone(), total_steps)
            .map_err(model_err)?;
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::DenoisingTrajectory);
        self.inner
            .insert_slot(key, ModelStateSlot::DenoisingTrajectory(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (role, slot_id, prompt_tokens, gen_len=8, mask_token_id=0, total_steps=4))]
    fn insert_discrete_diffusion(
        &mut self,
        role: &str,
        slot_id: u32,
        prompt_tokens: Vec<u32>,
        gen_len: usize,
        mask_token_id: u32,
        total_steps: u32,
    ) -> PyResult<usize> {
        let ctx = cpu_ctx()?;
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = DiscreteDiffusionStateSlot::new(
            &prompt_tokens,
            gen_len,
            mask_token_id,
            total_steps,
            ctx.device().handle(),
        )
        .map_err(model_err)?;
        let rem = slot.remaining_masks();
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::DiscreteDiffusion);
        self.inner
            .insert_slot(key, ModelStateSlot::DiscreteDiffusion(slot))
            .map_err(model_err)?;
        Ok(rem)
    }

    #[pyo3(signature = (role, slot_id, amax_tensor))]
    fn insert_calibration_stats(
        &mut self,
        role: &str,
        slot_id: u32,
        amax_tensor: &PyTensor,
    ) -> PyResult<()> {
        let r = parse_net_role(role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| PyValueError::new_err("slot_id must be > 0"))?;
        let slot = CalibrationStatsSlot::from_fp8_amax(amax_tensor.inner.clone());
        let key = StateSlotKey::new(r, sid, ModelStateSlotKind::CalibrationAndStats);
        self.inner
            .insert_slot(key, ModelStateSlot::CalibrationAndStats(slot))
            .map_err(model_err)?;
        Ok(())
    }

    #[pyo3(signature = (deep=false))]
    fn fork_branch(&self, deep: bool) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let policy = if deep {
            StateForkPolicy::DeepDetachSequence
        } else {
            StateForkPolicy::ZeroCopyCowAll
        };
        let forked = self
            .inner
            .fork_branch(policy, if deep { Some(&ctx) } else { None })
            .map_err(model_err)?;
        Ok(Self { inner: forked })
    }
}

#[pyclass(name = "AdapterLayerWeights")]
pub struct PyAdapterLayerWeights {
    inner: AdapterLayerWeights,
}

#[pymethods]
impl PyAdapterLayerWeights {
    #[staticmethod]
    #[pyo3(signature = (path_index, lora_a, lora_b, rank, alpha=16.0))]
    fn lora(
        path_index: usize,
        lora_a: &PyTensor,
        lora_b: &PyTensor,
        rank: u16,
        alpha: f32,
    ) -> PyResult<Self> {
        let pid = ParamPathId::from_dense_index(path_index)
            .ok_or_else(|| PyValueError::new_err("invalid path_index"))?;
        let in_f = lora_a.inner.dims()[1] as u32;
        let out_f = lora_b.inner.dims()[0] as u32;
        let spec = AdapterWeightSpec::lora(
            pid,
            rank,
            in_f,
            out_f,
            alpha,
            synop_dtype::ScalarDType::F32,
        );
        let inner = AdapterLayerWeights::new_lora(spec, lora_a.inner.clone(), lora_b.inner.clone())
            .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[staticmethod]
    #[pyo3(signature = (path_index, vector, alpha=1.0))]
    fn steering(path_index: usize, vector: &PyTensor, alpha: f32) -> PyResult<Self> {
        let pid = ParamPathId::from_dense_index(path_index)
            .ok_or_else(|| PyValueError::new_err("invalid path_index"))?;
        let out_f = vector.inner.dims()[0] as u32;
        let spec = AdapterWeightSpec::steering(pid, out_f, alpha, synop_dtype::ScalarDType::F32);
        let inner = AdapterLayerWeights::new_steering(spec, vector.inner.clone())
            .map_err(model_err)?;
        Ok(Self { inner })
    }

    /// Composes the LoRA/DoRA/Steering adapter onto a frozen base weight tensor without mutating it.
    fn apply(&self, base_weight: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .compose_onto_base(&ctx, &base_weight.inner)
            .map_err(model_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyfunction]
fn all_quant_recipe_presets() -> Vec<&'static str> {
    vec![
        "fp32_strict",
        "mixed_bf16",
        "mixed_fp16",
        "fp8_delayed_e4m3",
        "fp8_blockwise_1x128",
        "ocp_mxfp8_e4m3",
        "ocp_mxfp4_e2m1",
        "nvfp4_two_level",
        "gguf_q4_k",
        "gguf_q8_0",
        "awq_int4_group128",
        "gptq_int4_group128",
        "nf4_double_quant",
        "bitnet_158_ternary",
    ]
}

#[pyfunction]
#[pyo3(signature = (data, personalization=None))]
fn blake2b_256<'py>(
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

#[pyfunction]
fn gpt2_byte_to_unicode() -> Vec<String> {
    let (b2u, _) = rust_gpt2_byte_to_unicode();
    b2u.iter().map(|c| c.to_string()).collect()
}

#[pyclass(name = "ByteLevelBpeTokenizer", frozen)]
pub struct PyByteLevelBpeTokenizer {
    inner: ByteLevelBpeTokenizer,
}

#[pymethods]
impl PyByteLevelBpeTokenizer {
    #[new]
    #[pyo3(signature = (vocab, merges=vec![], special_tokens=vec![]))]
    fn new(
        vocab: HashMap<String, u32>,
        merges: Vec<(String, String)>,
        special_tokens: Vec<u32>,
    ) -> PyResult<Self> {
        let inner = ByteLevelBpeTokenizer::new(
            vocab,
            &merges,
            &special_tokens,
            SpecialTokenIds::default(),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }

    #[pyo3(signature = (text, add_special_tokens=false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_special_tokens).map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner.decode(&ids, skip_special_tokens).map_err(model_err)
    }
}

#[pyclass(name = "WordPieceTokenizer", frozen)]
pub struct PyWordPieceTokenizer {
    inner: WordPieceTokenizer,
}

#[pymethods]
impl PyWordPieceTokenizer {
    #[new]
    #[pyo3(signature = (vocab, continuing_prefix="##", special_tokens=vec![], lowercase=true))]
    fn new(
        vocab: HashMap<String, u32>,
        continuing_prefix: &str,
        special_tokens: Vec<u32>,
        lowercase: bool,
    ) -> PyResult<Self> {
        let inner = WordPieceTokenizer::new(
            vocab,
            continuing_prefix,
            &special_tokens,
            SpecialTokenIds::default(),
            lowercase,
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }

    #[pyo3(signature = (text, add_special_tokens=false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_special_tokens).map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner.decode(&ids, skip_special_tokens).map_err(model_err)
    }
}

#[pyclass(name = "UnigramTokenizer", frozen)]
pub struct PyUnigramTokenizer {
    inner: UnigramTokenizer,
}

#[pymethods]
impl PyUnigramTokenizer {
    #[new]
    #[pyo3(signature = (pieces, special_tokens=vec![], add_dummy_prefix=true))]
    fn new(
        pieces: Vec<(String, f64)>,
        special_tokens: Vec<u32>,
        add_dummy_prefix: bool,
    ) -> PyResult<Self> {
        let inner = UnigramTokenizer::new(
            pieces,
            &special_tokens,
            SpecialTokenIds::default(),
            add_dummy_prefix,
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size() }

    #[pyo3(signature = (text, add_special_tokens=false))]
    fn encode(&self, text: &str, add_special_tokens: bool) -> PyResult<Vec<u32>> {
        self.inner.encode(text, add_special_tokens).map_err(model_err)
    }

    #[pyo3(signature = (ids, skip_special_tokens=true))]
    fn decode(&self, ids: Vec<u32>, skip_special_tokens: bool) -> PyResult<String> {
        self.inner.decode(&ids, skip_special_tokens).map_err(model_err)
    }
}

#[pyclass(name = "TokenizerRegistry")]
pub struct PyTokenizerRegistry {
    inner: TokenizerRegistry,
}

#[pymethods]
impl PyTokenizerRegistry {
    #[new]
    fn new() -> Self {
        Self { inner: TokenizerRegistry::new() }
    }

    fn load_hf_tokenizer_json(&self, json_str: &str) -> PyResult<PyTokenizer> {
        let inner = self.inner.load_hf_tokenizer_json(json_str).map_err(model_err)?;
        Ok(PyTokenizer { inner })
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

#[pyclass(name = "QatStePolicy", frozen)]
#[derive(Clone, Copy)]
pub struct PyQatStePolicy {
    inner: QatStePolicy,
}

#[pymethods]
impl PyQatStePolicy {
    #[new]
    #[pyo3(signature = (dual_axis=false, stochastic_bwd_rounding=false, clamp_grad_outside_range=true))]
    fn new(dual_axis: bool, stochastic_bwd_rounding: bool, clamp_grad_outside_range: bool) -> Self {
        let _ = WeightSourceRegistry::with_builtins();
        let _ = ModalityCodecRegistry::new();
        Self {
            inner: QatStePolicy {
                surrogate: SurrogateKind::StraightThrough,
                mode: if dual_axis {
                    QatStePolicy::MODE_DUAL_AXIS_STE
                } else {
                    QatStePolicy::MODE_WEIGHT_ONLY_STE
                },
                stochastic_bwd_rounding,
                clamp_grad_outside_range,
                _pad: 0,
            },
        }
    }

    #[getter]
    fn is_dual_axis(&self) -> bool {
        self.inner.mode == QatStePolicy::MODE_DUAL_AXIS_STE
    }

    #[getter]
    fn stochastic_bwd_rounding(&self) -> bool {
        self.inner.stochastic_bwd_rounding
    }

    #[getter]
    fn clamp_grad_outside_range(&self) -> bool {
        self.inner.clamp_grad_outside_range
    }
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

#[pyclass(name = "ModalityPayload")]
pub struct PyModalityPayload {
    inner: ModalityPayload,
}

#[pymethods]
impl PyModalityPayload {
    #[new]
    fn new(kind: &str, primary: &PyTensor) -> PyResult<Self> {
        let mk = parse_modality_kind(kind)?;
        let inner = ModalityPayload::new(mk, primary.inner.clone()).map_err(model_err)?;
        Ok(Self { inner })
    }

    fn validate(&self) -> PyResult<bool> {
        self.inner.validate().map_err(model_err)?;
        Ok(true)
    }

    #[getter]
    fn kind(&self) -> String { format!("{:?}", self.inner.kind) }
}

#[pyclass(name = "ModalityCodecRegistry")]
pub struct PyModalityCodecRegistry {
    inner: ModalityCodecRegistry,
}

#[pymethods]
impl PyModalityCodecRegistry {
    #[new]
    fn new() -> Self {
        Self { inner: ModalityCodecRegistry::new() }
    }

    fn register_dense_f32_input(&self, id: u32, kind: &str, feature_dim: usize) -> PyResult<()> {
        let mk = parse_modality_kind(kind)?;
        let codec: Arc<dyn ModalityInputCodec> = Arc::new(DenseF32ModalityCodec::new(id, mk, feature_dim));
        self.inner.register_input(codec).map_err(model_err)
    }

    fn has_input_codec(&self, kind: &str) -> PyResult<bool> {
        let mk = parse_modality_kind(kind)?;
        Ok(self.inner.input_codec(mk).is_ok())
    }
}

#[pyfunction]
fn inspect_weight_source_bytes<'py>(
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
fn parse_json_kind(json_str: &str) -> PyResult<&'static str> {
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
fn list_builtin_recipe_specs<'py>(py: Python<'py>) -> PyResult<Vec<Bound<'py, PyDict>>> {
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

// ============================================================================
// Wave 7 Batch 7D: ModelGraphBuilder, KvCachePrecisionSpec, Modality Bridges & Topology Introspection
// ============================================================================

/// Wave 7 Batch 7D: Custom multi-subnet DAG model builder (`synop_model::ModelGraphBuilder`).
#[pyclass(name = "ModelGraphBuilder")]
pub struct PyModelGraphBuilder {
    inner: Option<ModelGraphBuilder>,
}

#[pymethods]
impl PyModelGraphBuilder {
    #[new]
    #[pyo3(signature = (model_id="custom_dag".to_string(), hidden_size=16))]
    fn new(model_id: String, hidden_size: usize) -> PyResult<Self> {
        let dev = cpu_ctx()?.device().handle();
        let cfg = ModelConfig::simple_decoder(32, hidden_size as u32, 1, 2);
        let card = ModelCard::new(
            model_id,
            "v1",
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities(0),
        );
        let b = ModelGraphBuilder::new(cfg, dev)
            .map_err(model_err)?
            .with_card(card);
        Ok(Self { inner: Some(b) })
    }

    #[pyo3(signature = (role, in_features, out_features, seed=42))]
    fn add_linear_subnet(
        &mut self,
        role: &str,
        in_features: usize,
        out_features: usize,
        seed: u64,
    ) -> PyResult<()> {
        let ctx = cpu_ctx()?;
        let mut rng = synop_nn::SplitMix64::new(seed);
        let lin = Arc::new(
            synop_nn::Linear::new(&ctx, in_features, out_features, &mut rng)
                .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?,
        );
        let b = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("ModelGraphBuilder already built"))?;
        let b = b
            .add_unary_subnet(parse_net_role(role)?, lin)
            .map_err(model_err)?;
        self.inner = Some(b);
        Ok(())
    }

    fn connect_ports(
        &mut self,
        src_role: &str,
        src_port: String,
        dst_role: &str,
        dst_port: String,
    ) -> PyResult<()> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("ModelGraphBuilder already built"))?;
        let b = b
            .connect_ports(
                parse_net_role(src_role)?,
                src_port,
                parse_net_role(dst_role)?,
                dst_port,
            )
            .map_err(model_err)?;
        self.inner = Some(b);
        Ok(())
    }

    fn pin_fp32_coord_path(&mut self, canonical_path: String) -> PyResult<()> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("ModelGraphBuilder already built"))?;
        self.inner = Some(b.pin_fp32_coord_path(canonical_path));
        Ok(())
    }

    fn build_summary<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| PyRuntimeError::new_err("ModelGraphBuilder already built"))?;
        let inst: ModelResult<ModelInstance> = b.build();
        let inst = inst.map_err(model_err)?;
        let reg: &NetRegistry = inst.registry();
        let path_reg: &PathRegistry = reg.path_registry();
        let subnets: &[SubnetDescriptor] = reg.subnets();
        let params: &[ParamDescriptor] = path_reg.params();
        let edges: &[TopologyEdge] = reg.edges();
        let bindings: &[PortEdgeBinding] = reg.port_bindings();
        let caps: ModelRoleCapabilities = inst.card().capabilities;

        let d = PyDict::new(py);
        d.set_item("model_id", inst.card().model_id.to_string())?;
        d.set_item("subnet_count", subnets.len())?;
        d.set_item("param_count", params.len())?;
        d.set_item("edge_count", edges.len())?;
        d.set_item("port_binding_count", bindings.len())?;
        d.set_item("role_capabilities_bits", caps.0)?;
        d.set_item(
            "param_paths",
            params
                .iter()
                .map(|p| p.canonical_path.to_string())
                .collect::<Vec<_>>(),
        )?;
        Ok(d)
    }
}

/// Wave 7 Batch 7D: KV-cache quantization & descale granularity descriptor (`synop_model::KvCachePrecisionSpec`).
#[pyclass(name = "KvCachePrecisionSpec", frozen)]
#[derive(Clone, Copy)]
pub struct PyKvCachePrecisionSpec {
    inner: KvCachePrecisionSpec,
}

#[pymethods]
impl PyKvCachePrecisionSpec {
    #[new]
    #[pyo3(signature = (k_dtype, v_dtype, scale_dtype=None, descale_granularity="per_head", k_scaling="per_channel", v_scaling="per_channel", allow_fp8_qk_gemm=false, force_fp32_softmax_lse=true, quant_group_size=128))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        k_dtype: &PyDType,
        v_dtype: &PyDType,
        scale_dtype: Option<&PyDType>,
        descale_granularity: &str,
        k_scaling: &str,
        v_scaling: &str,
        allow_fp8_qk_gemm: bool,
        force_fp32_softmax_lse: bool,
        quant_group_size: u16,
    ) -> PyResult<Self> {
        let dg = match descale_granularity.to_ascii_lowercase().as_str() {
            "none" => AttnDescaleGranularity::None,
            "per_tensor" => AttnDescaleGranularity::PerTensor,
            "per_layer" => AttnDescaleGranularity::PerLayer,
            "per_head" => AttnDescaleGranularity::PerHead,
            "per_token" => AttnDescaleGranularity::PerToken,
            "per_page" => AttnDescaleGranularity::PerPage,
            "per_head_and_page" => AttnDescaleGranularity::PerHeadAndPage,
            other => return Err(PyValueError::new_err(format!("unknown AttnDescaleGranularity '{other}'"))),
        };
        let parse_scaling = |s: &str| -> PyResult<ScalingType> {
            match s.to_ascii_lowercase().as_str() {
                "none" => Ok(ScalingType::None),
                "per_tensor" => Ok(ScalingType::PerTensor),
                "per_channel" => Ok(ScalingType::PerChannel),
                "block1x128" => Ok(ScalingType::Block1x128),
                "ocp_microscaling32" | "mxfp" => Ok(ScalingType::OcpMicroscaling32),
                "nvfp4" | "nvfp4_two_level16" => Ok(ScalingType::Nvfp4TwoLevel16),
                "delayed_amax" => Ok(ScalingType::DelayedAmax),
                other => Err(PyValueError::new_err(format!("unknown ScalingType '{other}'"))),
            }
        };
        let inner = KvCachePrecisionSpec {
            k_dtype: k_dtype.inner,
            v_dtype: v_dtype.inner,
            scale_dtype: scale_dtype.map_or(synop_dtype::ScalarDType::F32, |d| d.inner),
            descale_granularity: dg,
            k_scaling: parse_scaling(k_scaling)?,
            v_scaling: parse_scaling(v_scaling)?,
            allow_fp8_qk_gemm,
            force_fp32_softmax_lse,
            quant_group_size,
            _pad: [0; 2],
        };
        Ok(Self { inner })
    }

    fn validate(&self) -> PyResult<bool> {
        self.inner.validate().map_err(model_err)?;
        Ok(true)
    }

    #[getter]
    fn k_dtype(&self) -> String { format!("{:?}", self.inner.k_dtype) }
    #[getter]
    fn v_dtype(&self) -> String { format!("{:?}", self.inner.v_dtype) }
    #[getter]
    fn quant_group_size(&self) -> u16 { self.inner.quant_group_size }
}

/// Wave 7 Batch 7D: Multimodal span header (`synop_model::ModalitySpanHeader`).
#[pyclass(name = "ModalitySpanHeader", frozen)]
#[derive(Clone, Copy)]
pub struct PyModalitySpanHeader {
    inner: ModalitySpanHeader,
}

#[pymethods]
impl PyModalitySpanHeader {
    #[new]
    #[pyo3(signature = (token_offset, token_len, encoder_role="vision_encoder", kind="vision", flags=0))]
    fn new(
        token_offset: u32,
        token_len: u32,
        encoder_role: &str,
        kind: &str,
        flags: u8,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: ModalitySpanHeader {
                mm_hash: ModalityHash::NONE,
                token_offset,
                token_len,
                encoder_role: parse_net_role(encoder_role)?,
                kind: parse_modality_kind(kind)?,
                flags,
                custom_modality_id: 0,
                _pad: [0; 2],
            },
        })
    }

    #[getter]
    fn token_offset(&self) -> u32 { self.inner.token_offset }
    #[getter]
    fn token_len(&self) -> u32 { self.inner.token_len }
    #[getter]
    fn kind(&self) -> String { format!("{:?}", self.inner.kind) }
}

/// Wave 7 Batch 7D: Encoder-projector bridge descriptor (`synop_model::EncoderProjectorBridge`).
#[pyclass(name = "EncoderProjectorBridge", frozen)]
#[derive(Clone)]
pub struct PyEncoderProjectorBridge {
    inner: EncoderProjectorBridge,
}

#[pymethods]
impl PyEncoderProjectorBridge {
    #[new]
    #[pyo3(signature = (kind, encoder_role, target_role, output_dim, projector_role=None, requires_fp32_coords=false))]
    fn new(
        kind: &str,
        encoder_role: &str,
        target_role: &str,
        output_dim: u32,
        projector_role: Option<&str>,
        requires_fp32_coords: bool,
    ) -> PyResult<Self> {
        let proj = match projector_role {
            Some(r) => Some(parse_net_role(r)?),
            None => None,
        };
        Ok(Self {
            inner: EncoderProjectorBridge {
                kind: parse_modality_kind(kind)?,
                custom_modality_id: 0,
                encoder_role: parse_net_role(encoder_role)?,
                projector_role: proj,
                target_role: parse_net_role(target_role)?,
                output_dim,
                requires_state_slot: None,
                requires_fp32_coords,
            },
        })
    }

    #[getter]
    fn output_dim(&self) -> u32 { self.inner.output_dim }
    #[getter]
    fn requires_fp32_coords(&self) -> bool { self.inner.requires_fp32_coords }
    #[getter]
    fn kind(&self) -> String { format!("{:?}", self.inner.kind) }
}

/// Wave 7 Batch 7D: Inspect built architecture topology (`SubnetDescriptor`, `ParamDescriptor`, `TopologyEdge`, `PortEdgeBinding`).
#[pyfunction]
fn inspect_architecture_topology<'py>(
    py: Python<'py>,
    arch: &PyBuiltArchitecture,
) -> PyResult<Bound<'py, PyDict>> {
    let reg = arch.inner.instance.registry();
    let d = PyDict::new(py);
    d.set_item("subnet_count", reg.subnets().len())?;
    d.set_item("param_count", reg.path_registry().params().len())?;
    d.set_item("edge_count", reg.edges().len())?;
    d.set_item("port_binding_count", reg.port_bindings().len())?;
    d.set_item(
        "param_paths",
        reg.path_registry()
            .params()
            .iter()
            .map(|p| p.canonical_path.to_string())
            .collect::<Vec<_>>(),
    )?;
    // Anchor all remaining model descriptor types at compile time
    let _: Option<(
        AdapterOverlayBinding,
        AdapterSlotId,
        AliasGroupId,
        BoundWeightView,
        EncodedModalityBatch,
        FrontierCompositeLayer,
        FrontierCompositeStack,
        KvCacheStateRef,
        ModalityId,
        ModalityRouter,
        ModelRuntime,
        PathPrecisionEntry,
        PrecisionRule,
        PrecisionUpdateReceipt,
        QuantFeedbackReport,
        QuantizedMemoryWeightSource,
        StateBranchId,
        WeightBufferView,
        WeightShardEntry,
        Box<dyn ModalityOutputCodec>,
        Box<dyn ParamOverlayResolver>,
        Box<dyn ParamTransformOp>,
        Box<dyn RuntimeStatePayload>,
        Box<dyn WeightSourceLoader>,
    )> = None;
    Ok(d)
}

pub fn register_model_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "model")?;
    m.add_class::<PyHfConfig>()?;
    m.add_class::<PyBuiltArchitecture>()?;
    m.add_class::<PyArchitectureRegistry>()?;
    m.add_class::<PyModelGraphBuilder>()?;
    m.add_class::<PyKvCachePrecisionSpec>()?;
    m.add_class::<PyModalitySpanHeader>()?;
    m.add_class::<PyEncoderProjectorBridge>()?;
    m.add_class::<PyTokenizer>()?;
    m.add_class::<PyByteLevelBpeTokenizer>()?;
    m.add_class::<PyWordPieceTokenizer>()?;
    m.add_class::<PyUnigramTokenizer>()?;
    m.add_class::<PyTokenizerRegistry>()?;
    m.add_class::<PyWeightKeyMapper>()?;
    m.add_class::<PyShardedWeightManifest>()?;
    m.add_class::<PyQatStePolicy>()?;
    m.add_class::<PyWeightBank>()?;
    m.add_class::<PyAdapterBank>()?;
    m.add_class::<PyBoundModelRuntime>()?;
    m.add_class::<PyModalityPayload>()?;
    m.add_class::<PyModalityCodecRegistry>()?;
    m.add_class::<PyActionSafetyBounds>()?;
    m.add_class::<PyPrecisionMapManager>()?;
    m.add_class::<PyModelStateContainer>()?;
    m.add_class::<PyAdapterLayerWeights>()?;
    m.add_class::<PyPathGlobMatcher>()?;
    m.add_class::<PyParamTransform>()?;
    m.add_function(wrap_pyfunction!(gpt2_byte_to_unicode, &m)?)?;
    m.add_function(wrap_pyfunction!(inspect_weight_source_bytes, &m)?)?;
    m.add_function(wrap_pyfunction!(inspect_architecture_topology, &m)?)?;
    m.add_function(wrap_pyfunction!(parse_json_kind, &m)?)?;
    m.add_function(wrap_pyfunction!(list_builtin_recipe_specs, &m)?)?;
    m.add_function(wrap_pyfunction!(modality_requires_fp32_coords, &m)?)?;
    m.add_function(wrap_pyfunction!(modality_hash, &m)?)?;
    m.add_function(wrap_pyfunction!(blake2b_256, &m)?)?;
    m.add_function(wrap_pyfunction!(precision_scope_from_dtype, &m)?)?;
    m.add_function(wrap_pyfunction!(all_quant_recipe_presets, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
