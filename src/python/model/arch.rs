//! Submodule `model::arch` (split verbatim from `model.rs`).

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::DenseTensor;
use synop_model::{
    AdapterBank,
    AdapterOverlayBinding,
    AdapterSlotId,
    AliasGroupId,
    ArchitectureRegistry,
    BoundModelRuntime,
    BoundWeightView,
    BuiltArchitecture,
    EncodedModalityBatch,
    EncoderProjectorBridge,
    FrontierCompositeLayer,
    FrontierCompositeStack,
    HfConfig,
    KvCacheStateRef,
    ModalityId,
    ModalityOutputCodec,
    ModalityRouter,
    ModelArchFamily,
    ModelCard,
    ModelConfig,
    ModelExecutor,
    ModelGraphBuilder,
    ModelInstance,
    ModelResult,
    ModelRoleCapabilities,
    ModelRuntime,
    ModelStateContainer,
    NetRegistry,
    NetRole,
    ParamDescriptor,
    ParamOverlayResolver,
    ParamTransformOp,
    PathPrecisionEntry,
    PathRegistry,
    PortEdgeBinding,
    PrecisionMapManager,
    PrecisionRule,
    PrecisionUpdateReceipt,
    QuantFeedbackReport,
    QuantizedMemoryWeightSource,
    RuntimeStatePayload,
    StateBranchId,
    SubnetDescriptor,
    TopologyEdge,
    WeightBufferBinder,
    WeightBufferView,
    WeightShardEntry,
    WeightSourceLoader,
};
use synop_nn::TensorPacket;

use crate::python::{PyTensor, cpu_ctx};

use super::{
    PyAdapterBank,
    PyBoundModelRuntime,
    PyModelStateContainer,
    PyPrecisionMapManager,
    PyWeightBank,
    model_err,
    parse_modality_kind,
    parse_net_role,
    parse_quant_preset,
};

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
    pub(super) inner: BuiltArchitecture,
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
pub(super) fn inspect_architecture_topology<'py>(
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
