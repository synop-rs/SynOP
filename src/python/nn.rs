//! Layer 3 (`synop-nn`) PyO3 bindings exposed as `synop._core.nn`:
//! - Core & Spatial/Norm Layers: `Linear` (26-scheme `quantize_block`), `Embedding`, `RmsNorm`,
//!   `LayerNorm`, `GroupNorm`, `BatchNorm1d`, `BatchNorm2d`, `InstanceNorm2d`,
//!   `Conv1d`, `Conv2d`, `Conv3d`, `ConvTranspose2d`, `MaxPool2d`, `AvgPool2d`, `AdaptiveAvgPool2d`,
//!   `Upsample2d`, `PixelShuffle`, `PixelUnshuffle`, `Pad2d`, `Dropout`, `Dropout2d`, `DropPath`,
//!   `PReLU`, `Flatten`
//! - Residual Highways & Birkhoff Polytope: `build_helmert_basis`, `RaonHelmertRadialProjector`,
//!   `SinkhornKnoppProjector`, `ManifoldHyperConnection`
//! - Frontier Sequence & Attention: `MultiHeadAttention`, `UniversalAttention` (GQA/MLA),
//!   `SparseAttentionBlock` (MSA-2/Gated MLA), `LinearAttention` (KDA/GDN/GDN-2/GLA/SSD/DeltaNet/RetNet),
//!   `UniversalMoeBlock`, `LlamaConfig`, `LlamaForCausalLM`, `KvCache`, `SsmBlock`,
//!   `EngramMemoryBlock`, `HNetBlock`, `Fno2dBlock`, `TttLinearBlock`
//! - Diffusion / Flow / Discrete Diffusion (LLaDA/TiDAR/DiffusionGemma):
//!   `NoiseFlowScheduler`, `ConditionedDiTBlock`, `DiscreteDiffusionScheduler`
//! - Speculative Drafters: `MtpModuleChain`, `DFlashBlockDiffusionDrafter`, `DSparkConfidenceDrafter`
//! - Graph Neural Networks: `GraphBatch`, `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`,
//!   `GraphTransformerGpsBlock`
//! - Neuromorphic SNN: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`, `IzhikevichNeuron`,
//!   `SpikformerBlock`, `BitPackedSpikeLinear`, `EpropLinear`, `StdpSynapse`
//! - Embodied / World Models: `ActionConditionedDynamics`, `ContinuousActionHead`

use std::sync::Arc;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use synop_compute::{
    AelifParams, ComputeError, DenseTensor, InterpolateMode, QuantizedTensorQ4_0, SpikeResetMode,
    SurrogateGradKind, VoxelRulebook,
};
use synop_opschema::PrecisionPolicy;
use synop_tensor::ScatterReduceOp;
use synop_nn::{
    build_helmert_basis as rust_build_helmert_basis, join_param_path as rust_join_param_path,
    sparse_attn_forward, ActionConditionedDynamics, ActionConditionedDynamicsConfig,
    ActionHeadMode, ActionSafetyConfig, AdaptiveAvgPool2d, AelifNeuron, AelifSpikingBlock,
    AffinityKind, AlifNeuron, AttentionProjectionKind, AttentionResidualConnection,
    AudioVisualSyncBlock, AuxLossFreeBiasState, AvgPoolCompressor, AvgPool2d, AxialAttention,
    AxialAttentionConfig, BatchNorm1d, BatchNorm2d, BatchPrefetchIter, BirkhoffProjector,
    BitPackedSpikeLinear, CausalConv3d, ConditionedDiTBlock, ConditionedDiTConfig,
    ContinuousActionHead, Conv1d, Conv2d, Conv3d, ConvTranspose1d, ConvTranspose2d,
    DFlashBlockDiffusionDrafter, DSparkConfidenceDrafter, DataLoader, DataLoaderCursor, Dataset,
    DeformConv2d, DiffusionStepOptions, DiscreteDiffusionScheduler, DiscreteNoiseSchedule,
    DraftContext, DrafterKind, DropPath, Dropout, Dropout2d, DynamicChunkRouter, Embedding,
    EngramConfig, EngramMemoryBlock, EpropLinear, EquivariantTpLayer, ExecMode, Flatten,
    FlowChurnConfig, Fno2dBlock, ForwardCtx, FpsL2KMeansCompressor, GatV2Conv,
    GatedResidualConnection, GcnConv, GinConv, GlobalGraphPool, GraphBatch, GraphSageConv,
    GraphTransformerGpsBlock, GroupNorm, GruCell, HNetBlock, HNetConfig, HNetRaggedBackbone,
    HardwareAwareConfidenceScheduler, HeavyKvCompressor, HybridSequenceBlock, HyperConnection,
    IdentityCompressor, IdentityProjector, InputInjectionMode, InstanceNorm2d,
    InvariantPointAttention, IpaConfig, IzhikevichNeuron, KvCache, KvSequenceCompressor,
    LatentBottleneckProjector, LayerKvCache, LayerNorm, LifNeuron, Linear, LinearAttention,
    LinearAttentionConfig, LinearAttentionVariant, LlamaBlock, LlamaConfig, LlamaForCausalLM,
    LoopedTransformerBlock, LoopedTransformerConfig, LstmCell, LutTokenCanonicalizer, MMDiTBlock,
    MMDiTConfig, ManifoldHyperConnection, MaxPool2d, MemoryTableResidency, MoeBalancePolicy,
    MoeDispatchPolicy, MoeExpert, MoeLayer, MoeRoutingPlan, MoeRoutingTelemetry,
    MoeTokenProjector, Module, MpnnEdgeConv, MtpDepthHead, MtpModuleChain, MultiHeadAttention,
    MultiHeadNgramHasher, NoiseFlowScheduler, NoiseInjectionConfig, NoiseScheduleKind,
    NoopParamOverlay, PReLU, Pad2d, ParamOverlay, PixelShuffle, PixelUnshuffle, PlifNeuron,
    PortCrossFusionBlock, PortModule, PredictionType, QuantizedLinearQ4_0, QuantizedLlamaBlock,
    QuantizedLlamaForCausalLM, RGcnConv, RandomSampler, RaonHelmertRadialProjector, RemaskPolicy,
    ResidualBlock, ResidualConnection, ResidualStreamState, Rigid3D, RmsNorm, RoutingSelection,
    RunningNormStats, Sampler, SequenceMixer, SequenceMixerKind, SequentialSampler,
    SharedExpertBranch, SinkhornKnoppProjector, SnakeActivation, SoftmaxPoolCompressor,
    SparseAttentionBlock, SparseAttentionConfig, SparseAttentionVariant, SpectralConv1d,
    SpectralConv2d, SpeculativeDrafter, SpikformerBlock, SpikformerConfig, SplitMix64, SsmBlock,
    StandardResidual, StaticVerificationScheduler, StdpSynapse, SubmanifoldSparseConv3d,
    SwiGluExpert, SwiGluExpertBank, SwinWindowAttention, TensorDataset, TensorPacket,
    TiDarDualStepOutcome, TiDarJointLossReport, TokenCanonicalizer, TokenDropPolicy,
    TriangleAttention, TriangleAttnAxis, TriangleDirection, TriangleMultiplicativeUpdate,
    TttLinearBlock, UnaryModule, UnaryPortAdapter, UniversalAttention, UniversalAttentionConfig, UniversalMoeBlock, UniversalMoeConfig,
    UniversalMoeRouter, UnmaskStepOutcome, Upsample2d, VarianceType, VerificationLengthScheduler,
    WeightedRandomSampler, PORT_AUX_KL_LOSS, PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK,
    PORT_SELECTED_TOPK,
};

use super::autograd::{PyTape, PyTrackedTensor};
use super::foundation::PyQuantScheme;
use super::{cpu_ctx, PyTensor};

fn compute_err(e: ComputeError) -> PyErr {
    match e {
        ComputeError::InvalidArgument(_) => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

fn parse_surrogate(name: &str) -> PyResult<SurrogateGradKind> {
    match name.to_ascii_lowercase().as_str() {
        "fast_sigmoid" => Ok(SurrogateGradKind::FastSigmoid),
        "atan" => Ok(SurrogateGradKind::Atan),
        "superspike" | "super_spike" => Ok(SurrogateGradKind::SuperSpike),
        "triangular" => Ok(SurrogateGradKind::Triangular),
        other => Err(PyValueError::new_err(format!(
            "unknown surrogate gradient '{other}' (expected fast_sigmoid/atan/superspike/triangular)"
        ))),
    }
}

fn parse_reset_mode(name: &str) -> PyResult<SpikeResetMode> {
    match name.to_ascii_lowercase().as_str() {
        "hard" | "zero" | "zero_hard" => Ok(SpikeResetMode::ZeroHard),
        "soft" | "subtract" | "subtract_soft" => Ok(SpikeResetMode::SubtractSoft),
        other => Err(PyValueError::new_err(format!(
            "unknown reset_mode '{other}' (expected 'hard' or 'soft')"
        ))),
    }
}

fn parse_linear_attn_variant(name: &str) -> PyResult<LinearAttentionVariant> {
    match name.to_ascii_lowercase().as_str() {
        "standard" | "standard_linear" => Ok(LinearAttentionVariant::StandardLinear),
        "retnet" => Ok(LinearAttentionVariant::RetNet),
        "gla" => Ok(LinearAttentionVariant::Gla),
        "mamba2_ssd" | "ssd" => Ok(LinearAttentionVariant::Mamba2Ssd),
        "deltanet" => Ok(LinearAttentionVariant::DeltaNet),
        "gdn" => Ok(LinearAttentionVariant::Gdn),
        "gdn2" => Ok(LinearAttentionVariant::Gdn2),
        "kda" => Ok(LinearAttentionVariant::Kda),
        other => Err(PyValueError::new_err(format!(
            "unknown linear attention variant '{other}' (expected standard/retnet/gla/mamba2_ssd/deltanet/gdn/gdn2/kda)"
        ))),
    }
}

fn parse_scatter_reduce(name: &str) -> PyResult<ScatterReduceOp> {
    match name.to_ascii_lowercase().as_str() {
        "sum" => Ok(ScatterReduceOp::Sum),
        "mean" => Ok(ScatterReduceOp::Mean),
        "max" => Ok(ScatterReduceOp::Max),
        other => Err(PyValueError::new_err(format!(
            "unknown scatter reduce '{other}' (expected sum/mean/max)"
        ))),
    }
}

// ============================================================================
// Core Neural Layers: Linear, Embedding, Norms, Convs, Pools, Spatial
// ============================================================================

#[pyclass(name = "Linear")]
pub struct PyLinear {
    inner: Linear,
}

#[pymethods]
impl PyLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, bias=true, seed=42))]
    fn new(in_features: usize, out_features: usize, bias: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = if bias {
            Linear::new_with_bias(&ctx, in_features, out_features, &mut rng)
        } else {
            Linear::new(&ctx, in_features, out_features, &mut rng)
        }
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn in_features(&self) -> usize { self.inner.in_features }
    #[getter]
    fn out_features(&self) -> usize { self.inner.out_features }
    #[getter]
    fn weight(&self) -> PyTensor { PyTensor { inner: self.inner.weight.clone() } }
    #[getter]
    fn bias(&self) -> Option<PyTensor> {
        self.inner.bias.as_ref().cloned().map(|inner| PyTensor { inner })
    }
    fn set_weight(&mut self, weight: &PyTensor) { self.inner.weight = weight.inner.clone(); }
    #[pyo3(signature = (bias=None))]
    fn set_bias(&mut self, bias: Option<&PyTensor>) {
        self.inner.bias = bias.map(|b| b.inner.clone());
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }

    fn forward_train(
        &self,
        tape: &mut PyTape,
        x: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: y },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }

    fn quantize_block(&self, scheme: &PyQuantScheme) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: self.inner.quantize_block(&ctx, scheme.inner).map_err(compute_err)? })
    }

    fn __repr__(&self) -> String {
        format!(
            "Linear(in_features={}, out_features={}, bias={})",
            self.inner.in_features,
            self.inner.out_features,
            self.inner.bias.is_some()
        )
    }
}

#[pyclass(name = "Embedding")]
pub struct PyEmbedding {
    inner: Embedding,
}
#[pymethods]
impl PyEmbedding {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, seed=42))]
    fn new(vocab_size: usize, d_model: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: Embedding::new(&ctx, vocab_size, d_model, &mut rng).map_err(compute_err)? })
    }
    #[getter]
    fn weight(&self) -> PyTensor { PyTensor { inner: self.inner.weight.clone() } }
    fn forward(&self, ids: Vec<u32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let id_t = DenseTensor::from_slice::<u32>(&ctx, &[ids.len() as i64], &ids)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &id_t).map_err(compute_err)? })
    }
    fn __call__(&self, ids: Vec<u32>) -> PyResult<PyTensor> { self.forward(ids) }
}

#[pyclass(name = "RmsNorm")]
pub struct PyRmsNorm {
    inner: RmsNorm,
}
#[pymethods]
impl PyRmsNorm {
    #[new]
    #[pyo3(signature = (d_model, eps=1e-5))]
    fn new(d_model: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: RmsNorm::new(&ctx, d_model, eps).map_err(compute_err)? })
    }
    #[getter]
    fn weight(&self) -> PyTensor { PyTensor { inner: self.inner.weight.clone() } }
    #[getter]
    fn eps(&self) -> f32 { self.inner.eps }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
    fn forward_train(
        &self,
        tape: &mut PyTape,
        x: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let mut leaves = Vec::new();
        let y = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: y },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "LayerNorm")]
pub struct PyLayerNorm {
    inner: LayerNorm,
}
#[pymethods]
impl PyLayerNorm {
    #[new]
    #[pyo3(signature = (normalized_shape, eps=1e-5))]
    fn new(normalized_shape: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: LayerNorm::new(&ctx, normalized_shape, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "GroupNorm")]
pub struct PyGroupNorm {
    inner: GroupNorm,
}
#[pymethods]
impl PyGroupNorm {
    #[new]
    #[pyo3(signature = (num_groups, num_channels, eps=1e-5))]
    fn new(num_groups: usize, num_channels: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: GroupNorm::new(&ctx, num_groups, num_channels, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "BatchNorm1d")]
pub struct PyBatchNorm1d {
    inner: BatchNorm1d,
}
#[pymethods]
impl PyBatchNorm1d {
    #[new]
    #[pyo3(signature = (num_features, momentum=0.1, eps=1e-5))]
    fn new(num_features: usize, momentum: f32, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: BatchNorm1d::new(&ctx, num_features, momentum, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "BatchNorm2d")]
pub struct PyBatchNorm2d {
    inner: BatchNorm2d,
}
#[pymethods]
impl PyBatchNorm2d {
    #[new]
    #[pyo3(signature = (num_features, momentum=0.1, eps=1e-5))]
    fn new(num_features: usize, momentum: f32, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: BatchNorm2d::new(&ctx, num_features, momentum, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "InstanceNorm2d")]
pub struct PyInstanceNorm2d {
    inner: InstanceNorm2d,
}
#[pymethods]
impl PyInstanceNorm2d {
    #[new]
    #[pyo3(signature = (num_features, eps=1e-5))]
    fn new(num_features: usize, eps: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: InstanceNorm2d::new(&ctx, num_features, eps).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Conv1d")]
pub struct PyConv1d {
    inner: Conv1d,
}
#[pymethods]
impl PyConv1d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        dilation: usize,
        groups: usize,
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Conv1d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Conv2d")]
pub struct PyConv2d {
    inner: Conv2d,
}
#[pymethods]
impl PyConv2d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=[1, 1], padding=[0, 0], dilation=[1, 1], groups=1, bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        dilation: [usize; 2],
        groups: usize,
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Conv2d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Conv3d")]
pub struct PyConv3d {
    inner: Conv3d,
}
#[pymethods]
impl PyConv3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=[1, 1, 1], padding=[0, 0, 0], bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        stride: [usize; 3],
        padding: [usize; 3],
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Conv3d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "ConvTranspose2d")]
pub struct PyConvTranspose2d {
    inner: ConvTranspose2d,
}
#[pymethods]
impl PyConvTranspose2d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=[1, 1], padding=[0, 0], bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConvTranspose2d::new(
                &ctx, in_channels, out_channels, kernel_size, stride, padding, bias, &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "MaxPool2d", frozen)]
pub struct PyMaxPool2d { inner: MaxPool2d }
#[pymethods]
impl PyMaxPool2d {
    #[new]
    #[pyo3(signature = (kernel, stride=None, padding=[0, 0]))]
    fn new(kernel: [usize; 2], stride: Option<[usize; 2]>, padding: [usize; 2]) -> Self {
        Self { inner: MaxPool2d::new(kernel, stride.unwrap_or(kernel), padding) }
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "AvgPool2d", frozen)]
pub struct PyAvgPool2d { inner: AvgPool2d }
#[pymethods]
impl PyAvgPool2d {
    #[new]
    #[pyo3(signature = (kernel, stride=None, padding=[0, 0]))]
    fn new(kernel: [usize; 2], stride: Option<[usize; 2]>, padding: [usize; 2]) -> Self {
        Self { inner: AvgPool2d::new(kernel, stride.unwrap_or(kernel), padding) }
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "AdaptiveAvgPool2d", frozen)]
pub struct PyAdaptiveAvgPool2d { inner: AdaptiveAvgPool2d }
#[pymethods]
impl PyAdaptiveAvgPool2d {
    #[new]
    fn new(out_hw: [usize; 2]) -> Self { Self { inner: AdaptiveAvgPool2d::new(out_hw) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Upsample2d", frozen)]
pub struct PyUpsample2d { inner: Upsample2d }
#[pymethods]
impl PyUpsample2d {
    #[new]
    #[pyo3(signature = (out_hw, mode="bilinear", align_corners=false))]
    fn new(out_hw: [usize; 2], mode: &str, align_corners: bool) -> PyResult<Self> {
        let m = match mode.to_ascii_lowercase().as_str() {
            "nearest" => InterpolateMode::Nearest,
            "bilinear" => InterpolateMode::Bilinear,
            other => return Err(PyValueError::new_err(format!("unknown mode '{other}'"))),
        };
        Ok(Self { inner: Upsample2d::new(out_hw, m, align_corners) })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "PixelShuffle", frozen)]
pub struct PyPixelShuffle { inner: PixelShuffle }
#[pymethods]
impl PyPixelShuffle {
    #[new]
    fn new(upscale_factor: usize) -> Self { Self { inner: PixelShuffle::new(upscale_factor) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "PixelUnshuffle", frozen)]
pub struct PyPixelUnshuffle { inner: PixelUnshuffle }
#[pymethods]
impl PyPixelUnshuffle {
    #[new]
    fn new(downscale_factor: usize) -> Self { Self { inner: PixelUnshuffle::new(downscale_factor) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Pad2d", frozen)]
pub struct PyPad2d { inner: Pad2d }
#[pymethods]
impl PyPad2d {
    #[new]
    #[pyo3(signature = (pad, mode="zero"))]
    fn new(pad: [usize; 4], mode: &str) -> PyResult<Self> {
        let inner = match mode.to_ascii_lowercase().as_str() {
            "zero" | "constant" => Pad2d::zero(pad),
            "reflect" | "reflection" => Pad2d::reflection(pad),
            "replicate" | "replication" => Pad2d::replication(pad),
            other => return Err(PyValueError::new_err(format!("unknown pad mode '{other}'"))),
        };
        Ok(Self { inner })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Dropout", frozen)]
pub struct PyDropout { inner: Dropout }
#[pymethods]
impl PyDropout {
    #[new]
    #[pyo3(signature = (p=0.5))]
    fn new(p: f32) -> Self { Self { inner: Dropout { p } } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "Dropout2d", frozen)]
pub struct PyDropout2d { inner: Dropout2d }
#[pymethods]
impl PyDropout2d {
    #[new]
    #[pyo3(signature = (p=0.5))]
    fn new(p: f32) -> Self { Self { inner: Dropout2d::new(p) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "DropPath", frozen)]
pub struct PyDropPath { inner: DropPath }
#[pymethods]
impl PyDropPath {
    #[new]
    #[pyo3(signature = (drop_prob=0.1))]
    fn new(drop_prob: f32) -> Self { Self { inner: DropPath::new(drop_prob) } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "PReLU")]
pub struct PyPReLU { inner: PReLU }
#[pymethods]
impl PyPReLU {
    #[new]
    #[pyo3(signature = (num_parameters=1, init=0.25))]
    fn new(num_parameters: usize, init: f32) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: PReLU::new(&ctx, num_parameters, init).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "Flatten", frozen)]
pub struct PyFlatten { inner: Flatten }
#[pymethods]
impl PyFlatten {
    #[new]
    #[pyo3(signature = (start_dim=1))]
    fn new(start_dim: usize) -> Self { Self { inner: Flatten { start_dim } } }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

// ============================================================================
// Birkhoff Polytope / mHC Residual Projectors (Raon Helmert & Sinkhorn-Knopp)
// ============================================================================

#[pyfunction]
fn build_helmert_basis(n: usize) -> PyResult<Vec<f32>> {
    rust_build_helmert_basis(n).map_err(compute_err)
}

#[pyclass(name = "RaonHelmertRadialProjector")]
pub struct PyRaonHelmertRadialProjector {
    inner: RaonHelmertRadialProjector,
}
#[pymethods]
impl PyRaonHelmertRadialProjector {
    #[new]
    #[pyo3(signature = (num_branches, eta=0.0))]
    fn new(num_branches: usize, eta: f32) -> PyResult<Self> {
        Ok(Self { inner: RaonHelmertRadialProjector::new(num_branches, eta).map_err(compute_err)? })
    }
    #[getter]
    fn method_name(&self) -> &'static str { self.inner.method_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    #[getter]
    fn param_len(&self) -> usize { self.inner.param_len() }
    #[getter]
    fn eta(&self) -> f32 { self.inner.eta() }
    fn helmert_q(&self) -> Vec<f32> { self.inner.helmert_q().to_vec() }
    fn project(&self, z_params: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner.project(&z_params).map_err(compute_err)
    }
    #[pyo3(signature = (z_params, eta_override=None))]
    fn project_detailed<'py>(
        &self,
        py: Python<'py>,
        z_params: Vec<f32>,
        eta_override: Option<f32>,
    ) -> PyResult<Bound<'py, PyDict>> {
        let (h, phi, e, rho, gamma) = self
            .inner
            .project_detailed(&z_params, eta_override)
            .map_err(compute_err)?;
        let d = PyDict::new(py);
        d.set_item("H", h)?;
        d.set_item("Phi", phi)?;
        d.set_item("E", e)?;
        d.set_item("rho", rho)?;
        d.set_item("gamma", gamma)?;
        Ok(d)
    }
}

#[pyclass(name = "SinkhornKnoppProjector")]
pub struct PySinkhornKnoppProjector {
    inner: SinkhornKnoppProjector,
}
#[pymethods]
impl PySinkhornKnoppProjector {
    #[new]
    #[pyo3(signature = (num_branches, iters=20))]
    fn new(num_branches: usize, iters: usize) -> PyResult<Self> {
        Ok(Self { inner: SinkhornKnoppProjector::new(num_branches, iters).map_err(compute_err)? })
    }
    #[getter]
    fn method_name(&self) -> &'static str { self.inner.method_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    #[getter]
    fn param_len(&self) -> usize { self.inner.param_len() }
    fn project(&self, params: Vec<f32>) -> PyResult<Vec<f32>> {
        self.inner.project(&params).map_err(compute_err)
    }
}

#[pyclass(name = "ManifoldHyperConnection")]
pub struct PyManifoldHyperConnection {
    inner: ManifoldHyperConnection,
}
#[pymethods]
impl PyManifoldHyperConnection {
    #[staticmethod]
    #[pyo3(signature = (num_branches, eta=0.0, seed=42))]
    fn raon_helmert(num_branches: usize, eta: f32, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_raon_helmert(num_branches, eta, seed)
                .map_err(compute_err)?,
        })
    }
    #[staticmethod]
    #[pyo3(signature = (num_branches, iters=20, seed=42))]
    fn sinkhorn(num_branches: usize, iters: usize, seed: u64) -> PyResult<Self> {
        Ok(Self {
            inner: ManifoldHyperConnection::new_sinkhorn(num_branches, iters, seed)
                .map_err(compute_err)?,
        })
    }
    fn mixing_matrix(&self) -> PyResult<Vec<f32>> {
        self.inner.mixing_matrix().map_err(compute_err)
    }
}

// ============================================================================
// Frontier Attention, Linear Attention, Sparse Attention, MoE & LLM
// ============================================================================

#[pyclass(name = "MultiHeadAttention")]
pub struct PyMultiHeadAttention { inner: MultiHeadAttention }
#[pymethods]
impl PyMultiHeadAttention {
    #[new]
    #[pyo3(signature = (d_model, n_heads, seed=42))]
    fn new(d_model: usize, n_heads: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: MultiHeadAttention::new(&ctx, d_model, n_heads, &mut rng).map_err(compute_err)? })
    }
    #[pyo3(signature = (q_in, kv_in, is_causal=false))]
    fn forward(&self, q_in: &PyTensor, kv_in: &PyTensor, is_causal: bool) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_infer(&ctx, &q_in.inner, &kv_in.inner, is_causal).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "UniversalAttention")]
pub struct PyUniversalAttention { inner: UniversalAttention }
#[pymethods]
impl PyUniversalAttention {
    #[staticmethod]
    #[pyo3(signature = (d_model, n_heads, n_kv_heads=None, rope_theta=10000.0, seed=42))]
    fn causal_gqa(
        d_model: usize,
        n_heads: usize,
        n_kv_heads: Option<usize>,
        rope_theta: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::causal_gqa(d_model, n_heads, n_kv_heads.unwrap_or(n_heads), rope_theta);
        Ok(Self { inner: UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }

    #[staticmethod]
    #[pyo3(signature = (d_model, n_heads, qk_norm=false, seed=42))]
    fn bidirectional(d_model: usize, n_heads: usize, qk_norm: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = UniversalAttentionConfig::bidirectional(d_model, n_heads, qk_norm);
        Ok(Self { inner: UniversalAttention::new_gqa(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }

    #[staticmethod]
    #[pyo3(signature = (d_model, n_heads, q_lora_rank, kv_lora_rank, qk_head_dim, v_head_dim, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn causal_mla(
        d_model: usize,
        n_heads: usize,
        q_lora_rank: usize,
        kv_lora_rank: usize,
        qk_head_dim: usize,
        v_head_dim: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: UniversalAttention::new_mla(
                &ctx,
                d_model,
                n_heads,
                q_lora_rank,
                kv_lora_rank,
                qk_head_dim,
                v_head_dim,
                synop_nn::AttentionMaskMode::Causal,
                synop_nn::PositionEncodingKind::Rope { theta: 10000.0, pos_offset: 0 },
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }

    #[pyo3(signature = (hidden, encoder_kv=None, mask=None, position_ids=None))]
    fn forward(
        &self,
        hidden: &PyTensor,
        encoder_kv: Option<&PyTensor>,
        mask: Option<&PyTensor>,
        position_ids: Option<&PyTensor>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .forward_attention_with_overlay(
                &ctx,
                &hidden.inner,
                encoder_kv.map(|t| &t.inner),
                mask.map(|t| &t.inner),
                position_ids.map(|t| &t.inner),
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
    fn __call__(&self, hidden: &PyTensor) -> PyResult<PyTensor> {
        self.forward(hidden, None, None, None)
    }
}

#[pyclass(name = "SparseAttentionBlock")]
pub struct PySparseAttentionBlock { inner: SparseAttentionBlock }
#[pymethods]
impl PySparseAttentionBlock {
    #[staticmethod]
    #[pyo3(signature = (d_model, num_q_heads, head_dim, rotary_dim, block_tokens=4, top_k_blocks=2, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn gated_mla(
        d_model: usize,
        num_q_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
        block_tokens: usize,
        top_k_blocks: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let cfg = SparseAttentionConfig::gated_mla(
            d_model, num_q_heads, head_dim, rotary_dim, block_tokens, top_k_blocks,
        );
        Ok(Self { inner: SparseAttentionBlock::new(&ctx, cfg, None, seed).map_err(compute_err)? })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: sparse_attn_forward(&ctx, &self.inner, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "LinearAttention")]
pub struct PyLinearAttention { inner: LinearAttention }
#[pymethods]
impl PyLinearAttention {
    #[new]
    #[pyo3(signature = (variant, d_model, n_heads, seed=42))]
    fn new(variant: &str, d_model: usize, n_heads: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let v = parse_linear_attn_variant(variant)?;
        let cfg = LinearAttentionConfig::for_variant(v, d_model, n_heads);
        Ok(Self { inner: LinearAttention::new(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }

    #[pyo3(signature = (hidden, init_state=None))]
    fn forward(
        &self,
        hidden: &PyTensor,
        init_state: Option<&PyTensor>,
    ) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (y, st) = self
            .inner
            .forward_linear_attn_with_state(
                &ctx,
                &hidden.inner,
                init_state.map(|s| &s.inner),
                "",
                &NoopParamOverlay,
            )
            .map_err(compute_err)?;
        Ok((PyTensor { inner: y }, PyTensor { inner: st }))
    }
}

#[pyclass(name = "UniversalMoeBlock")]
pub struct PyUniversalMoeBlock { inner: UniversalMoeBlock }
#[pymethods]
impl PyUniversalMoeBlock {
    #[new]
    #[pyo3(signature = (d_model, num_routed_experts, top_k, d_ffn_routed, num_shared_experts=0, d_ffn_shared=0, latent_dim=None, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        num_routed_experts: usize,
        top_k: usize,
        d_ffn_routed: usize,
        num_shared_experts: usize,
        d_ffn_shared: usize,
        latent_dim: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let cfg = UniversalMoeConfig {
            d_model,
            latent_dim,
            use_latent_norm: latent_dim.is_some(),
            num_routed_experts,
            top_k,
            d_ffn_routed,
            num_shared_experts,
            d_ffn_shared: if d_ffn_shared == 0 { d_ffn_routed } else { d_ffn_shared },
            gated_shared_expert: false,
            affinity: AffinityKind::Softmax,
            selection: RoutingSelection::StandardTopK,
            norm_topk_prob: true,
            routed_scaling_factor: 1.0,
            bias_update_gamma: 0.001,
            balance_policy: MoeBalancePolicy::default(),
            dispatch_policy: MoeDispatchPolicy::Dropless,
        };
        Ok(Self { inner: UniversalMoeBlock::new(&ctx, cfg, seed).map_err(compute_err)? })
    }

    fn forward<'py>(&self, py: Python<'py>, x: &PyTensor) -> PyResult<(PyTensor, Bound<'py, PyDict>)> {
        let ctx = cpu_ctx()?;
        let (y, tel) = self.inner.forward_moe(&ctx, &x.inner).map_err(compute_err)?;
        let d = PyDict::new(py);
        d.set_item("total_balance_loss", tel.total_balance_loss)?;
        d.set_item("load_cv", tel.load_cv)?;
        d.set_item("dropped_assignments", tel.dropped_assignments)?;
        d.set_item("expert_loads", tel.expert_loads)?;
        Ok((PyTensor { inner: y }, d))
    }
}

#[pyclass(name = "LlamaConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyLlamaConfig { inner: LlamaConfig }
#[pymethods]
impl PyLlamaConfig {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, n_layers, n_heads, n_kv_heads=None, d_ff=None, rope_theta=10000.0, rms_eps=1e-5))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        vocab_size: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        n_kv_heads: Option<usize>,
        d_ff: Option<usize>,
        rope_theta: f32,
        rms_eps: f32,
    ) -> PyResult<Self> {
        let cfg = LlamaConfig {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            n_kv_heads: n_kv_heads.unwrap_or(n_heads),
            d_ff: d_ff.unwrap_or(d_model * 4),
            rope_theta,
            rms_eps,
        };
        cfg.validate().map_err(compute_err)?;
        Ok(Self { inner: cfg })
    }
    #[getter]
    fn vocab_size(&self) -> usize { self.inner.vocab_size }
    #[getter]
    fn d_model(&self) -> usize { self.inner.d_model }
    #[getter]
    fn n_layers(&self) -> usize { self.inner.n_layers }
}

#[pyclass(name = "KvCache")]
pub struct PyKvCache { inner: KvCache }
#[pymethods]
impl PyKvCache {
    #[new]
    fn new(
        n_layers: usize,
        batch_size: usize,
        n_kv_heads: usize,
        max_seq_len: usize,
        head_dim: usize,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: KvCache::new(&ctx, n_layers, batch_size, n_kv_heads, max_seq_len, head_dim)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "LlamaForCausalLM")]
pub struct PyLlamaForCausalLM { inner: LlamaForCausalLM }
#[pymethods]
impl PyLlamaForCausalLM {
    #[new]
    #[pyo3(signature = (cfg, seed=42))]
    fn new(cfg: &PyLlamaConfig, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LlamaForCausalLM::init_deterministic(&ctx, cfg.inner, seed).map_err(compute_err)?,
        })
    }

    fn forward(&self, token_ids: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &token_ids.inner).map_err(compute_err)? })
    }

    fn decode_step(&self, next_token_ids: &PyTensor, cache: &mut PyKvCache) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .decode_step(&ctx, &next_token_ids.inner, &mut cache.inner)
                .map_err(compute_err)?,
        })
    }

    fn forward_backward(&self, token_ids: &PyTensor, targets: &PyTensor) -> PyResult<(f32, Vec<PyTensor>)> {
        let ctx = cpu_ctx()?;
        let (loss, grads) = self
            .inner
            .forward_backward(ctx, PrecisionPolicy::Fp32Strict, &token_ids.inner, &targets.inner)
            .map_err(compute_err)?;
        Ok((loss, grads.into_iter().map(|inner| PyTensor { inner }).collect()))
    }
}

#[pyclass(name = "SsmBlock")]
pub struct PySsmBlock { inner: SsmBlock }
#[pymethods]
impl PySsmBlock {
    #[new]
    #[pyo3(signature = (d_model, d_state=16, seed=42))]
    fn new(d_model: usize, d_state: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: SsmBlock::new(&ctx, d_model, d_state, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "EngramMemoryBlock")]
pub struct PyEngramMemoryBlock { inner: EngramMemoryBlock }
#[pymethods]
impl PyEngramMemoryBlock {
    #[new]
    #[pyo3(signature = (d_model, d_mem, vocab_size, ngram_orders=vec![2, 3], heads_per_order=2, base_buckets_per_head=128, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        d_mem: usize,
        vocab_size: usize,
        ngram_orders: Vec<usize>,
        heads_per_order: usize,
        base_buckets_per_head: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let cfg = EngramConfig {
            d_model,
            d_mem,
            ngram_orders,
            heads_per_order,
            base_buckets_per_head,
            residency: MemoryTableResidency::DeviceHbm,
        };
        let canon = Arc::new(LutTokenCanonicalizer::identity(vocab_size));
        Ok(Self { inner: EngramMemoryBlock::new(&ctx, cfg, canon, seed).map_err(compute_err)? })
    }
    fn forward(&self, hidden: &PyTensor, token_ids: Vec<u32>) -> PyResult<(PyTensor, f32)> {
        let ctx = cpu_ctx()?;
        let (y, gate_mean) = self
            .inner
            .forward_engram(&ctx, &hidden.inner, &token_ids)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: y }, gate_mean))
    }
}

#[pyclass(name = "HNetBlock")]
pub struct PyHNetBlock { inner: HNetBlock }
#[pymethods]
impl PyHNetBlock {
    #[new]
    #[pyo3(signature = (d_byte, d_main, n_main_heads, n_main_kv_heads=None, d_ff_byte=None, d_ff_main=None, boundary_threshold=0.5, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_byte: usize,
        d_main: usize,
        n_main_heads: usize,
        n_main_kv_heads: Option<usize>,
        d_ff_byte: Option<usize>,
        d_ff_main: Option<usize>,
        boundary_threshold: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = HNetConfig {
            d_byte,
            d_main,
            n_main_heads,
            n_main_kv_heads: n_main_kv_heads.unwrap_or(n_main_heads),
            d_ff_byte: d_ff_byte.unwrap_or(d_byte * 2),
            d_ff_main: d_ff_main.unwrap_or(d_main * 2),
            boundary_threshold,
            norm_eps: 1e-5,
        };
        Ok(Self { inner: HNetBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, hidden: &PyTensor) -> PyResult<(PyTensor, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        let (y, probs) = self
            .inner
            .forward_hnet_with_overlay(&ctx, &hidden.inner, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: y }, probs))
    }
}

#[pyclass(name = "Fno2dBlock")]
pub struct PyFno2dBlock { inner: Fno2dBlock }
#[pymethods]
impl PyFno2dBlock {
    #[new]
    #[pyo3(signature = (channels, grid_h, grid_w, modes_h, modes_w, seed=42))]
    fn new(
        channels: usize,
        grid_h: usize,
        grid_w: usize,
        modes_h: usize,
        modes_w: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: Fno2dBlock::new(&ctx, channels, grid_h, grid_w, modes_h, modes_w, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_grid(&ctx, &x.inner).map_err(compute_err)? })
    }
    fn __call__(&self, x: &PyTensor) -> PyResult<PyTensor> { self.forward(x) }
}

#[pyclass(name = "TttLinearBlock")]
pub struct PyTttLinearBlock { inner: TttLinearBlock }
#[pymethods]
impl PyTttLinearBlock {
    #[new]
    #[pyo3(signature = (hidden_size, mini_batch_size=4, base_lr=0.1, seed=42))]
    fn new(hidden_size: usize, mini_batch_size: usize, base_lr: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: TttLinearBlock::new(&ctx, hidden_size, mini_batch_size, base_lr, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (y, w, b) = self.inner.forward_adapt(&ctx, &x.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: y }, PyTensor { inner: w }, PyTensor { inner: b }))
    }
}

// ============================================================================
// Diffusion / Flow / Discrete Diffusion (LLaDA / TiDAR / DiffusionGemma)
// ============================================================================

#[pyclass(name = "NoiseFlowScheduler", frozen)]
pub struct PyNoiseFlowScheduler { inner: NoiseFlowScheduler }
#[pymethods]
impl PyNoiseFlowScheduler {
    #[staticmethod]
    #[pyo3(signature = (shift=1.0))]
    fn rectified_flow(shift: f32) -> PyResult<Self> {
        Ok(Self { inner: NoiseFlowScheduler::rectified_flow(shift).map_err(compute_err)? })
    }
    #[staticmethod]
    #[pyo3(signature = (num_train_steps=1000, eta=0.0))]
    fn ddim_default(num_train_steps: usize, eta: f32) -> PyResult<Self> {
        Ok(Self { inner: NoiseFlowScheduler::ddim_default(num_train_steps, eta).map_err(compute_err)? })
    }
    fn timesteps(&self, num_inference_steps: usize) -> PyResult<Vec<f32>> {
        self.inner.timesteps(num_inference_steps).map_err(compute_err)
    }
    fn add_noise(&self, clean_x0: &PyTensor, noise: &PyTensor, t_norm: f32) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.add_noise(&ctx, &clean_x0.inner, &noise.inner, t_norm).map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (model_output, t_curr, t_next, x_t, seed=None))]
    fn step(
        &self,
        model_output: &PyTensor,
        t_curr: f32,
        t_next: f32,
        x_t: &PyTensor,
        seed: Option<(u64, u64)>,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .step(&ctx, &model_output.inner, t_curr, t_next, &x_t.inner, seed)
                .map_err(compute_err)?,
        })
    }
    #[staticmethod]
    #[pyo3(signature = (batch, mean=0.0, std=1.0, seed=42, step_idx=0))]
    fn sample_logit_normal_timesteps(
        batch: usize,
        mean: f32,
        std: f32,
        seed: u64,
        step_idx: u64,
    ) -> Vec<f32> {
        NoiseFlowScheduler::sample_logit_normal_timesteps(batch, mean, std, seed, step_idx)
    }
    #[staticmethod]
    #[pyo3(signature = (timesteps, dim, max_period=10000.0))]
    fn sinusoidal_timestep_embedding(timesteps: Vec<f32>, dim: usize, max_period: f32) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: NoiseFlowScheduler::sinusoidal_timestep_embedding(&ctx, &timesteps, dim, max_period)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "ConditionedDiTBlock")]
pub struct PyConditionedDiTBlock { inner: ConditionedDiTBlock }
#[pymethods]
impl PyConditionedDiTBlock {
    #[new]
    #[pyo3(signature = (d_model, d_cond, n_heads, d_ff=None, seed=42))]
    fn new(
        d_model: usize,
        d_cond: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ConditionedDiTConfig::standard(d_model, d_cond, n_heads, d_ff.unwrap_or(d_model * 4));
        Ok(Self { inner: ConditionedDiTBlock::new(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, hidden: &PyTensor, cond: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_dit_with_overlay(&ctx, &hidden.inner, &cond.inner, None, None, None, "", &NoopParamOverlay)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "DiscreteDiffusionScheduler", frozen)]
pub struct PyDiscreteDiffusionScheduler { inner: DiscreteDiffusionScheduler }
#[pymethods]
impl PyDiscreteDiffusionScheduler {
    #[staticmethod]
    fn llada_default(vocab_size: usize, mask_token_id: u32) -> Self {
        Self { inner: DiscreteDiffusionScheduler::llada_default(vocab_size, mask_token_id) }
    }
    #[staticmethod]
    fn diffusion_gemma_default(vocab_size: usize, mask_token_id: u32, block_size: usize) -> Self {
        Self {
            inner: DiscreteDiffusionScheduler::diffusion_gemma_default(vocab_size, mask_token_id, block_size),
        }
    }
    #[staticmethod]
    fn tidar_default(vocab_size: usize, mask_token_id: u32) -> Self {
        Self { inner: DiscreteDiffusionScheduler::tidar_default(vocab_size, mask_token_id) }
    }
    #[pyo3(signature = (clean_ids, prompt_len, t, seed=42))]
    fn forward_corrupt_tokens(
        &self,
        clean_ids: Vec<u32>,
        prompt_len: usize,
        t: f32,
        seed: u64,
    ) -> (Vec<u32>, Vec<bool>) {
        self.inner.forward_corrupt_tokens(&clean_ids, prompt_len, t, seed)
    }
    fn compute_masked_diffusion_elbo_loss(
        &self,
        logits: &PyTensor,
        clean_ids: Vec<Vec<u32>>,
        mask_flags: Vec<Vec<bool>>,
        t: f32,
    ) -> PyResult<(f32, usize)> {
        let ctx = cpu_ctx()?;
        self.inner
            .compute_masked_diffusion_elbo_loss(&ctx, &logits.inner, &clean_ids, &mask_flags, t)
            .map_err(compute_err)
    }
}

// ============================================================================
// Speculative Drafters: MTP, DFlash, DSpark
// ============================================================================

fn draft_proposal_to_dict<'py>(
    py: Python<'py>,
    prop: synop_nn::DraftProposal,
) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("draft_tokens", prop.draft_tokens)?;
    d.set_item("draft_probs", prop.draft_probs)?;
    d.set_item("step_confidences", prop.step_confidences)?;
    d.set_item("drafter_forward_passes", prop.drafter_forward_passes)?;
    Ok(d)
}

#[pyclass(name = "MtpModuleChain")]
pub struct PyMtpModuleChain { inner: MtpModuleChain }
#[pymethods]
impl PyMtpModuleChain {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, depth=3, loss_weight=0.3, seed=42))]
    fn new(vocab_size: usize, d_model: usize, depth: usize, loss_weight: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpModuleChain::new(&ctx, vocab_size, d_model, depth, loss_weight, seed)
                .map_err(compute_err)?,
        })
    }
    fn compute_mtp_training_loss(
        &self,
        h_seq: &PyTensor,
        token_ids: Vec<Vec<u32>>,
    ) -> PyResult<(f32, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        self.inner
            .compute_mtp_training_loss(&ctx, &h_seq.inner, &token_ids)
            .map_err(compute_err)
    }
    #[pyo3(signature = (last_hidden, anchor_tokens, draft_len=3))]
    fn propose_draft<'py>(
        &self,
        py: Python<'py>,
        last_hidden: &PyTensor,
        anchor_tokens: Vec<u32>,
        draft_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.inner.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        draft_proposal_to_dict(py, prop)
    }
}

#[pyclass(name = "DFlashBlockDiffusionDrafter")]
pub struct PyDFlashBlockDiffusionDrafter { inner: DFlashBlockDiffusionDrafter }
#[pymethods]
impl PyDFlashBlockDiffusionDrafter {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, block_len=4, num_injected_layers=2, seed=42))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        block_len: usize,
        num_injected_layers: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DFlashBlockDiffusionDrafter::new(
                &ctx, vocab_size, d_model, block_len, num_injected_layers, seed,
            )
            .map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (last_hidden, anchor_tokens, target_layer_contexts=vec![], draft_len=4))]
    fn propose_draft<'py>(
        &self,
        py: Python<'py>,
        last_hidden: &PyTensor,
        anchor_tokens: Vec<u32>,
        target_layer_contexts: Vec<PyRef<'_, PyTensor>>,
        draft_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.inner.clone(),
            anchor_tokens,
            target_layer_contexts: target_layer_contexts.iter().map(|t| t.inner.clone()).collect(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        draft_proposal_to_dict(py, prop)
    }
}

#[pyclass(name = "DSparkConfidenceDrafter")]
pub struct PyDSparkConfidenceDrafter { inner: DSparkConfidenceDrafter }
#[pymethods]
impl PyDSparkConfidenceDrafter {
    #[new]
    #[pyo3(signature = (vocab_size, d_model, low_rank=16, max_steps=6, seed=42))]
    fn new(
        vocab_size: usize,
        d_model: usize,
        low_rank: usize,
        max_steps: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: DSparkConfidenceDrafter::new(&ctx, vocab_size, d_model, low_rank, max_steps, seed)
                .map_err(compute_err)?,
        })
    }
    #[pyo3(signature = (last_hidden, anchor_tokens, draft_len=4))]
    fn propose_draft<'py>(
        &self,
        py: Python<'py>,
        last_hidden: &PyTensor,
        anchor_tokens: Vec<u32>,
        draft_len: usize,
    ) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let dctx = DraftContext {
            last_hidden: last_hidden.inner.clone(),
            anchor_tokens,
            target_layer_contexts: Vec::new(),
        };
        let sched = StaticVerificationScheduler { draft_len };
        let prop = self
            .inner
            .propose_draft(&ctx, &dctx, &sched, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        draft_proposal_to_dict(py, prop)
    }
}

// ============================================================================
// Graph Neural Networks (GNN)
// ============================================================================

#[pyclass(name = "GraphBatch")]
#[derive(Clone)]
pub struct PyGraphBatch { inner: GraphBatch }
#[pymethods]
impl PyGraphBatch {
    #[new]
    #[pyo3(signature = (num_nodes, edge_src, edge_dst, node_graph_id=None, num_graphs=1))]
    fn new(
        num_nodes: usize,
        edge_src: Vec<usize>,
        edge_dst: Vec<usize>,
        node_graph_id: Option<Vec<usize>>,
        num_graphs: usize,
    ) -> Self {
        Self {
            inner: GraphBatch {
                num_nodes,
                edge_src,
                edge_dst,
                edge_attr: None,
                edge_type: None,
                node_graph_id: node_graph_id.unwrap_or_else(|| vec![0; num_nodes]),
                num_graphs: num_graphs.max(1),
            },
        }
    }
    #[getter]
    fn num_nodes(&self) -> usize { self.inner.num_nodes }
    #[getter]
    fn num_edges(&self) -> usize { self.inner.edge_src.len() }
}

#[pyclass(name = "GcnConv")]
pub struct PyGcnConv { inner: GcnConv }
#[pymethods]
impl PyGcnConv {
    #[new]
    #[pyo3(signature = (in_features, out_features, seed=42))]
    fn new(in_features: usize, out_features: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: GcnConv::new(&ctx, in_features, out_features, &mut rng).map_err(compute_err)? })
    }
    fn forward(
        &self,
        x: &PyTensor,
        edge_src: &PyTensor,
        edge_dst: &PyTensor,
        edge_weight: &PyTensor,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_infer(&ctx, &x.inner, &edge_src.inner, &edge_dst.inner, &edge_weight.inner)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "GatV2Conv")]
pub struct PyGatV2Conv { inner: GatV2Conv }
#[pymethods]
impl PyGatV2Conv {
    #[new]
    #[pyo3(signature = (in_dim, out_head_dim, num_heads, neg_slope=0.2, seed=42))]
    fn new(in_dim: usize, out_head_dim: usize, num_heads: usize, neg_slope: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GatV2Conv::new(&ctx, in_dim, out_head_dim, num_heads, neg_slope, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GraphSageConv")]
pub struct PyGraphSageConv { inner: GraphSageConv }
#[pymethods]
impl PyGraphSageConv {
    #[new]
    #[pyo3(signature = (in_dim, out_dim, agg="mean", l2_normalize=true, seed=42))]
    fn new(in_dim: usize, out_dim: usize, agg: &str, l2_normalize: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GraphSageConv::new(&ctx, in_dim, out_dim, parse_scatter_reduce(agg)?, l2_normalize, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GinConv")]
pub struct PyGinConv { inner: GinConv }
#[pymethods]
impl PyGinConv {
    #[new]
    #[pyo3(signature = (in_dim, hidden_dim, out_dim, init_eps=0.0, seed=42))]
    fn new(in_dim: usize, hidden_dim: usize, out_dim: usize, init_eps: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GinConv::new(&ctx, in_dim, hidden_dim, out_dim, init_eps, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GraphTransformerGpsBlock")]
pub struct PyGraphTransformerGpsBlock { inner: GraphTransformerGpsBlock }
#[pymethods]
impl PyGraphTransformerGpsBlock {
    #[new]
    #[pyo3(signature = (hidden_size, num_heads, ffn_hidden=None, seed=42))]
    fn new(hidden_size: usize, num_heads: usize, ffn_hidden: Option<usize>, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GraphTransformerGpsBlock::new(
                &ctx, hidden_size, num_heads, ffn_hidden.unwrap_or(hidden_size * 2), &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_graph(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

// ============================================================================
// Neuromorphic SNN Suite
// ============================================================================

#[pyclass(name = "LifNeuron", frozen)]
pub struct PyLifNeuron { inner: LifNeuron }
#[pymethods]
impl PyLifNeuron {
    #[new]
    #[pyo3(signature = (beta=0.9, threshold=1.0, surrogate_alpha=2.0))]
    fn new(beta: f32, threshold: f32, surrogate_alpha: f32) -> Self {
        Self { inner: LifNeuron { beta, threshold, surrogate_alpha } }
    }
    fn step(&self, x: &PyTensor, v_prev: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (sp, vn) = self.inner.step_infer(&ctx, &x.inner, &v_prev.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: sp }, PyTensor { inner: vn }))
    }
}

#[pyclass(name = "PlifNeuron")]
pub struct PyPlifNeuron { inner: PlifNeuron }
#[pymethods]
impl PyPlifNeuron {
    #[new]
    #[pyo3(signature = (num_neurons, init_beta=0.9, threshold=1.0, surrogate="fast_sigmoid", surrogate_alpha=4.0, reset_mode="soft"))]
    fn new(
        num_neurons: usize,
        init_beta: f32,
        threshold: f32,
        surrogate: &str,
        surrogate_alpha: f32,
        reset_mode: &str,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: PlifNeuron::new(
                &ctx, num_neurons, init_beta, threshold, parse_surrogate(surrogate)?,
                surrogate_alpha, parse_reset_mode(reset_mode)?,
            )
            .map_err(compute_err)?,
        })
    }
    fn effective_betas(&self) -> PyResult<Vec<f32>> {
        let ctx = cpu_ctx()?;
        self.inner.effective_betas(&ctx).map_err(compute_err)
    }
    fn step(&self, x: &PyTensor, v_prev: &PyTensor) -> PyResult<(PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (s, vn, vp) = self.inner.step(&ctx, &x.inner, &v_prev.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: s }, PyTensor { inner: vn }, PyTensor { inner: vp }))
    }
    fn forward_sequence(&self, inputs: Vec<PyRef<'_, PyTensor>>) -> PyResult<(Vec<PyTensor>, PyTensor)> {
        let ctx = cpu_ctx()?;
        let owned: Vec<DenseTensor> = inputs.iter().map(|t| t.inner.clone()).collect();
        let (spikes, final_v, _, _) = self.inner.forward_sequence(&ctx, &owned).map_err(compute_err)?;
        Ok((
            spikes.into_iter().map(|inner| PyTensor { inner }).collect(),
            PyTensor { inner: final_v },
        ))
    }
}

#[pyclass(name = "AlifNeuron", frozen)]
pub struct PyAlifNeuron { inner: AlifNeuron }
#[pymethods]
impl PyAlifNeuron {
    #[new]
    #[pyo3(signature = (beta_mem=0.9, rho_adapt=0.95, base_threshold=1.0, beta_adapt=0.2, reset_mode="soft"))]
    fn new(
        beta_mem: f32,
        rho_adapt: f32,
        base_threshold: f32,
        beta_adapt: f32,
        reset_mode: &str,
    ) -> PyResult<Self> {
        Ok(Self {
            inner: AlifNeuron::new(
                beta_mem, rho_adapt, base_threshold, beta_adapt, parse_reset_mode(reset_mode)?,
            ),
        })
    }
    fn step(
        &self,
        x: &PyTensor,
        v_prev: &PyTensor,
        a_prev: &PyTensor,
    ) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (s, vn, an, th) = self
            .inner
            .step(&ctx, &x.inner, &v_prev.inner, &a_prev.inner)
            .map_err(compute_err)?;
        Ok((
            PyTensor { inner: s },
            PyTensor { inner: vn },
            PyTensor { inner: an },
            PyTensor { inner: th },
        ))
    }
}

#[pyclass(name = "AelifNeuron")]
pub struct PyAelifNeuron { inner: AelifNeuron }
#[pymethods]
impl PyAelifNeuron {
    #[new]
    #[pyo3(signature = (num_neurons, preset="regular_spiking", surrogate="fast_sigmoid", surrogate_alpha=4.0))]
    fn new(
        num_neurons: usize,
        preset: &str,
        surrogate: &str,
        surrogate_alpha: f32,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let p = match preset.to_ascii_lowercase().as_str() {
            "adapting" | "regular_spiking" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => return Err(PyValueError::new_err(format!("unknown AELIF preset '{other}'"))),
        };
        Ok(Self {
            inner: AelifNeuron::new(&ctx, num_neurons, p, parse_surrogate(surrogate)?, surrogate_alpha)
                .map_err(compute_err)?,
        })
    }
    fn step(
        &self,
        current: &PyTensor,
        v_prev: &PyTensor,
        w_prev: &PyTensor,
    ) -> PyResult<(PyTensor, PyTensor, PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (s, vn, wn, vp) = self
            .inner
            .step(&ctx, &current.inner, &v_prev.inner, &w_prev.inner)
            .map_err(compute_err)?;
        Ok((
            PyTensor { inner: s },
            PyTensor { inner: vn },
            PyTensor { inner: wn },
            PyTensor { inner: vp },
        ))
    }
}

#[pyclass(name = "IzhikevichNeuron", frozen)]
pub struct PyIzhikevichNeuron { inner: IzhikevichNeuron }
#[pymethods]
impl PyIzhikevichNeuron {
    #[staticmethod]
    fn regular_spiking() -> Self { Self { inner: IzhikevichNeuron::regular_spiking() } }
    #[staticmethod]
    fn fast_spiking() -> Self { Self { inner: IzhikevichNeuron::fast_spiking() } }
    #[staticmethod]
    fn chattering() -> Self { Self { inner: IzhikevichNeuron::chattering() } }
    fn init_state(&self, n: usize) -> (Vec<f32>, Vec<f32>) { self.inner.init_state(n) }
    fn step(&self, i_ext: Vec<f32>, mut v: Vec<f32>, mut u: Vec<f32>) -> PyResult<(Vec<f32>, Vec<f32>, Vec<f32>)> {
        let sp = self.inner.step(&i_ext, &mut v, &mut u).map_err(compute_err)?;
        Ok((sp, v, u))
    }
}

#[pyclass(name = "SpikformerBlock")]
pub struct PySpikformerBlock { inner: SpikformerBlock }
#[pymethods]
impl PySpikformerBlock {
    #[new]
    #[pyo3(signature = (hidden_size, num_heads, ffn_hidden=None, num_timesteps=4, beta=0.9, threshold=1.0, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        hidden_size: usize,
        num_heads: usize,
        ffn_hidden: Option<usize>,
        num_timesteps: usize,
        beta: f32,
        threshold: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = SpikformerConfig {
            hidden_size,
            num_heads,
            ffn_hidden: ffn_hidden.unwrap_or(hidden_size * 2),
            num_timesteps,
            beta,
            threshold,
        };
        Ok(Self { inner: SpikformerBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)? })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "BitPackedSpikeLinear")]
pub struct PyBitPackedSpikeLinear { inner: BitPackedSpikeLinear }
#[pymethods]
impl PyBitPackedSpikeLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, bias=true, seed=42))]
    fn new(in_features: usize, out_features: usize, bias: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: BitPackedSpikeLinear::new(&ctx, in_features, out_features, bias, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward_events(&self, spikes: &PyTensor) -> PyResult<(PyTensor, usize, f32)> {
        let ctx = cpu_ctx()?;
        let (y, active, density) = self.inner.forward_events(&ctx, &spikes.inner).map_err(compute_err)?;
        Ok((PyTensor { inner: y }, active, density))
    }
}

#[pyclass(name = "EpropLinear")]
pub struct PyEpropLinear { inner: EpropLinear }
#[pymethods]
impl PyEpropLinear {
    #[new]
    #[pyo3(signature = (in_features, out_features, beta_mem=0.9, threshold=1.0, seed=42))]
    fn new(in_features: usize, out_features: usize, beta_mem: f32, threshold: f32, seed: u64) -> Self {
        let mut rng = SplitMix64::new(seed);
        Self { inner: EpropLinear::new(in_features, out_features, beta_mem, threshold, &mut rng) }
    }
    #[pyo3(signature = (x_pre, learning_signal=None))]
    fn step_and_accumulate(&mut self, x_pre: Vec<f32>, learning_signal: Option<Vec<f32>>) -> PyResult<Vec<f32>> {
        self.inner
            .step_and_accumulate(&x_pre, learning_signal.as_deref())
            .map_err(compute_err)
    }
}

#[pyclass(name = "StdpSynapse")]
pub struct PyStdpSynapse { inner: StdpSynapse }
#[pymethods]
impl PyStdpSynapse {
    #[new]
    #[pyo3(signature = (in_features, out_features, init_weight=0.5, decay_pre=0.9, decay_post=0.9, a_plus=0.01, a_minus=0.01))]
    fn new(
        in_features: usize,
        out_features: usize,
        init_weight: f32,
        decay_pre: f32,
        decay_post: f32,
        a_plus: f32,
        a_minus: f32,
    ) -> Self {
        Self {
            inner: StdpSynapse::new(
                in_features, out_features, init_weight, decay_pre, decay_post, a_plus, a_minus,
            ),
        }
    }
    fn update(&mut self, s_pre: Vec<f32>, s_post: Vec<f32>) -> PyResult<()> {
        self.inner.update(&s_pre, &s_post).map_err(compute_err)
    }
    #[getter]
    fn weight(&self) -> Vec<f32> { self.inner.weight.clone() }
}

// ============================================================================
// Embodied / Physical World Models
// ============================================================================

#[pyclass(name = "ActionConditionedDynamics")]
pub struct PyActionConditionedDynamics { inner: ActionConditionedDynamics }
#[pymethods]
impl PyActionConditionedDynamics {
    #[new]
    #[pyo3(signature = (d_latent, d_action, d_cond, n_heads, d_ff=None, with_reward_head=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_latent: usize,
        d_action: usize,
        d_cond: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        with_reward_head: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = ActionConditionedDynamicsConfig {
            d_latent,
            d_action,
            d_cond,
            n_heads,
            d_ff: d_ff.unwrap_or(d_latent * 2),
            with_reward_head,
            norm_eps: 1e-5,
        };
        Ok(Self { inner: ActionConditionedDynamics::new(&ctx, &cfg, &mut rng).map_err(compute_err)? })
    }
    fn step_dynamics(&self, latent: &PyTensor, action: &PyTensor) -> PyResult<(PyTensor, Option<PyTensor>)> {
        let ctx = cpu_ctx()?;
        let (next_z, rew) = self
            .inner
            .step_dynamics_with_overlay(&ctx, &latent.inner, &action.inner, None, None, None, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: next_z }, rew.map(|inner| PyTensor { inner })))
    }
}

#[pyclass(name = "ContinuousActionHead")]
pub struct PyContinuousActionHead { inner: ContinuousActionHead }
#[pymethods]
impl PyContinuousActionHead {
    #[new]
    #[pyo3(signature = (d_cond, d_hidden, horizon, action_dim, mode="direct", limit=1.0, max_delta=None, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_cond: usize,
        d_hidden: usize,
        horizon: usize,
        action_dim: usize,
        mode: &str,
        limit: f32,
        max_delta: Option<f32>,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let m = match mode.to_ascii_lowercase().as_str() {
            "direct" | "direct_regression" => ActionHeadMode::DirectRegression,
            "flow" | "flow_velocity" => ActionHeadMode::FlowVelocity,
            other => return Err(PyValueError::new_err(format!("unknown action mode '{other}'"))),
        };
        let safety = ActionSafetyConfig::symmetric(action_dim, limit, max_delta).map_err(compute_err)?;
        Ok(Self {
            inner: ContinuousActionHead::new(&ctx, d_cond, d_hidden, horizon, action_dim, m, safety, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, cond: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_action_with_overlay(&ctx, &cond.inner, None, None, None, "", &NoopParamOverlay)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "DeformConv2d")]
pub struct PyDeformConv2d { inner: DeformConv2d }
#[pymethods]
impl PyDeformConv2d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size=[3, 3], stride=[1, 1], padding=[1, 1], seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 2],
        stride: [usize; 2],
        padding: [usize; 2],
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: DeformConv2d::new(&ctx, in_channels, out_channels, kernel_size, stride, padding, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "SpectralConv1d")]
pub struct PySpectralConv1d { inner: SpectralConv1d }
#[pymethods]
impl PySpectralConv1d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, modes, seed=42))]
    fn new(in_channels: usize, out_channels: usize, modes: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SpectralConv1d::new(&ctx, in_channels, out_channels, modes, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "SpectralConv2d")]
pub struct PySpectralConv2d { inner: SpectralConv2d }
#[pymethods]
impl PySpectralConv2d {
    #[new]
    #[pyo3(signature = (c_in, c_out, modes_h, modes_w, seed=42))]
    fn new(c_in: usize, c_out: usize, modes_h: usize, modes_w: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SpectralConv2d::new(&ctx, c_in, c_out, modes_h, modes_w, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "EquivariantTpLayer")]
pub struct PyEquivariantTpLayer { inner: EquivariantTpLayer }
#[pymethods]
impl PyEquivariantTpLayer {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, seed=42))]
    fn new(in_channels: usize, out_channels: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: EquivariantTpLayer::new(&ctx, in_channels, out_channels, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, coords: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_infer(&ctx, &x.inner, &coords.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "AelifSpikingBlock")]
pub struct PyAelifSpikingBlock { inner: AelifSpikingBlock }
#[pymethods]
impl PyAelifSpikingBlock {
    #[new]
    #[pyo3(signature = (hidden_dim, time_steps=4, preset="adapting", seed=42))]
    fn new(hidden_dim: usize, time_steps: usize, preset: &str, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let p = match preset.to_ascii_lowercase().as_str() {
            "adapting" | "rs" => AelifParams::adapting(),
            "bursting" => AelifParams::bursting(),
            "tonic" => AelifParams::tonic(),
            other => return Err(PyValueError::new_err(format!("unknown AELIF preset '{other}'"))),
        };
        Ok(Self {
            inner: AelifSpikingBlock::new(&ctx, hidden_dim, time_steps, p, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "MpnnEdgeConv")]
pub struct PyMpnnEdgeConv { inner: MpnnEdgeConv }
#[pymethods]
impl PyMpnnEdgeConv {
    #[new]
    #[pyo3(signature = (node_dim, edge_dim, out_dim, seed=42))]
    fn new(node_dim: usize, edge_dim: usize, out_dim: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: MpnnEdgeConv::new(&ctx, node_dim, edge_dim, out_dim, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "RGcnConv")]
pub struct PyRGcnConv { inner: RGcnConv }
#[pymethods]
impl PyRGcnConv {
    #[new]
    #[pyo3(signature = (in_dim, out_dim, num_relations, num_bases=2, seed=42))]
    fn new(in_dim: usize, out_dim: usize, num_relations: usize, num_bases: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: RGcnConv::new(&ctx, in_dim, out_dim, num_relations, num_bases, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor { inner: self.inner.forward_infer(&ctx, &x.inner, &graph.inner).map_err(compute_err)? })
    }
}

#[pyclass(name = "GlobalGraphPool", frozen)]
pub struct PyGlobalGraphPool { inner: GlobalGraphPool }
#[pymethods]
impl PyGlobalGraphPool {
    #[new]
    #[pyo3(signature = (op="mean"))]
    fn new(op: &str) -> PyResult<Self> {
        Ok(Self { inner: GlobalGraphPool::new(parse_scatter_reduce(op)?) })
    }
    fn forward(&self, node_features: &PyTensor, graph: &PyGraphBatch) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &node_features.inner, &graph.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "MultiHeadNgramHasher", frozen)]
pub struct PyMultiHeadNgramHasher { inner: MultiHeadNgramHasher }
#[pymethods]
impl PyMultiHeadNgramHasher {
    #[new]
    #[pyo3(signature = (ngram_orders=vec![2, 3], heads_per_order=2, base_buckets=128))]
    fn new(ngram_orders: Vec<usize>, heads_per_order: usize, base_buckets: usize) -> PyResult<Self> {
        Ok(Self {
            inner: MultiHeadNgramHasher::new(ngram_orders, heads_per_order, base_buckets)
                .map_err(compute_err)?,
        })
    }
    #[getter]
    fn num_total_heads(&self) -> usize { self.inner.num_total_heads() }
    #[getter]
    fn total_entries(&self) -> usize { self.inner.total_entries() }
    fn hash_sequence(&self, canonical_ids: Vec<u32>) -> Vec<i32> {
        self.inner.hash_sequence(&canonical_ids)
    }
}

#[pyclass(name = "DynamicChunkRouter")]
pub struct PyDynamicChunkRouter { inner: DynamicChunkRouter }
#[pymethods]
impl PyDynamicChunkRouter {
    #[new]
    #[pyo3(signature = (d_byte, threshold=0.5, seed=42))]
    fn new(d_byte: usize, threshold: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self { inner: DynamicChunkRouter::new(&ctx, d_byte, threshold, &mut rng).map_err(compute_err)? })
    }
    fn route(&self, h: &PyTensor) -> PyResult<(Vec<f32>, Vec<bool>)> {
        let ctx = cpu_ctx()?;
        self.inner.route(&ctx, &h.inner, "", &NoopParamOverlay).map_err(compute_err)
    }
}

#[pyclass(name = "HardwareAwareConfidenceScheduler", frozen)]
pub struct PyHardwareAwareConfidenceScheduler { inner: HardwareAwareConfidenceScheduler }
#[pymethods]
impl PyHardwareAwareConfidenceScheduler {
    #[new]
    #[pyo3(signature = (min_len=1, max_len=16, survival_stop_threshold=0.25))]
    fn new(min_len: usize, max_len: usize, survival_stop_threshold: f32) -> Self {
        let mut inner = HardwareAwareConfidenceScheduler::default();
        inner.min_len = min_len;
        inner.max_len = max_len;
        inner.survival_stop_threshold = survival_stop_threshold;
        Self { inner }
    }
    fn should_stop_drafting(&self, step_confidences: Vec<f32>) -> bool {
        self.inner.should_stop_drafting(&step_confidences)
    }
    fn choose_verify_length(&self, step_confidences: Vec<f32>) -> usize {
        self.inner.choose_verify_length(&step_confidences)
    }
}

#[pyclass(name = "HyperConnection")]
pub struct PyHyperConnection { inner: HyperConnection }
#[pymethods]
impl PyHyperConnection {
    #[new]
    #[pyo3(signature = (num_branches=4, seed=42))]
    fn new(num_branches: usize, seed: u64) -> PyResult<Self> {
        Ok(Self { inner: HyperConnection::new(num_branches, seed).map_err(compute_err)? })
    }
    #[getter]
    fn connection_name(&self) -> &'static str { self.inner.connection_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    fn apply_step(&self, x: &PyTensor, sublayer_out: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::init_multi_branch(&ctx, &x.inner, self.inner.num_branches())
            .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, &sublayer_out.inner)
            .map_err(compute_err)?;
        let out = self.inner.collapse_to_single(&ctx, &merged).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "GatedResidualConnection")]
pub struct PyGatedResidualConnection { inner: GatedResidualConnection }
#[pymethods]
impl PyGatedResidualConnection {
    #[new]
    #[pyo3(signature = (d_model, num_branches=4, seed=42))]
    fn new(d_model: usize, num_branches: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self { inner: GatedResidualConnection::new(&ctx, d_model, num_branches, seed).map_err(compute_err)? })
    }
    #[getter]
    fn connection_name(&self) -> &'static str { self.inner.connection_name() }
    #[getter]
    fn num_branches(&self) -> usize { self.inner.num_branches() }
    fn apply_step(&self, x: &PyTensor, sublayer_out: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::init_multi_branch(&ctx, &x.inner, self.inner.num_branches())
            .map_err(compute_err)?;
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, &sublayer_out.inner)
            .map_err(compute_err)?;
        let out = self.inner.collapse_to_single(&ctx, &merged).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "AttentionResidualConnection", frozen)]
pub struct PyAttentionResidualConnection { inner: AttentionResidualConnection }
#[pymethods]
impl PyAttentionResidualConnection {
    #[staticmethod]
    #[pyo3(signature = (d_model, seed=42))]
    fn full_attn_res(d_model: usize, seed: u64) -> Self {
        Self { inner: AttentionResidualConnection::full_attn_res(d_model, seed) }
    }
    #[staticmethod]
    #[pyo3(signature = (d_model, seed=42))]
    fn block_attn_res(d_model: usize, seed: u64) -> Self {
        Self { inner: AttentionResidualConnection::block_attn_res(d_model, seed) }
    }
    #[getter]
    fn connection_name(&self) -> &'static str { self.inner.connection_name() }
    fn attend_over_depth(&self, candidates: Vec<PyRef<'_, PyTensor>>) -> PyResult<(PyTensor, Vec<f32>)> {
        let ctx = cpu_ctx()?;
        let refs: Vec<&DenseTensor> = candidates.iter().map(|t| &t.inner).collect();
        let (out, weights) = self.inner.attend_over_depth(&ctx, &refs).map_err(compute_err)?;
        Ok((PyTensor { inner: out }, weights))
    }
}

// ============================================================================
// Wave 5 Batch 5A: RNNs, LoopedTransformer, Q4_0 Linear, MoE/KV Components, DataLoader
// ============================================================================

#[pyfunction]
fn join_param_path(prefix: &str, name: &str) -> String {
    rust_join_param_path(prefix, name)
}

#[pyclass(name = "GruCell")]
pub struct PyGruCell {
    inner: GruCell,
}

#[pymethods]
impl PyGruCell {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, seed=42))]
    fn new(input_size: usize, hidden_size: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: GruCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(compute_err)?,
        })
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }

    fn unroll_train(
        &self,
        tape: &mut PyTape,
        xs: Vec<PyRef<'_, PyTrackedTensor>>,
        h0: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let out = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: out },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "LstmCell")]
pub struct PyLstmCell {
    inner: LstmCell,
}

#[pymethods]
impl PyLstmCell {
    #[new]
    #[pyo3(signature = (input_size, hidden_size, seed=42))]
    fn new(input_size: usize, hidden_size: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: LstmCell::new(&ctx, input_size, hidden_size, &mut rng).map_err(compute_err)?,
        })
    }

    #[getter]
    fn hidden_size(&self) -> usize {
        self.inner.hidden_size
    }

    fn unroll_train(
        &self,
        tape: &mut PyTape,
        xs: Vec<PyRef<'_, PyTrackedTensor>>,
        h0: &PyTrackedTensor,
        c0: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let x_vec: Vec<_> = xs.iter().map(|t| t.inner.clone()).collect();
        let mut leaves = Vec::new();
        let (hn, cn) = self
            .inner
            .unroll_train(&mut tape.inner, &x_vec, &h0.inner, &c0.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: hn },
            PyTrackedTensor { inner: cn },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "LoopedTransformerBlock")]
pub struct PyLoopedTransformerBlock {
    inner: LoopedTransformerBlock,
}

#[pymethods]
impl PyLoopedTransformerBlock {
    #[new]
    #[pyo3(signature = (d_model, d_ff, num_heads=2, max_loops=4, min_loops=1, halting_threshold=None, injection_mode="additive", seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        d_ff: usize,
        num_heads: usize,
        max_loops: usize,
        min_loops: usize,
        halting_threshold: Option<f32>,
        injection_mode: &str,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inj = match injection_mode.to_ascii_lowercase().as_str() {
            "none" => InputInjectionMode::None,
            "additive" => InputInjectionMode::Additive,
            "gated" => InputInjectionMode::Gated,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown injection_mode '{other}' (expected none/additive/gated)"
                )))
            }
        };
        let cfg = LoopedTransformerConfig {
            d_model,
            d_ff,
            min_loops: min_loops.max(1),
            max_loops: max_loops.max(min_loops.max(1)),
            input_injection: inj,
            use_step_embedding: true,
            halting_threshold,
            norm_eps: 1e-5,
        };
        let attn_cfg = UniversalAttentionConfig::causal_gqa(d_model, num_heads, num_heads, 10000.0);
        let mixer: Arc<dyn SequenceMixer> = Arc::new(
            UniversalAttention::new_gqa(&ctx, &attn_cfg, &mut rng).map_err(compute_err)?,
        );
        let inner = LoopedTransformerBlock::new(&ctx, cfg, vec![mixer], &mut rng)
            .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (x, override_max_loops=None))]
    fn forward(&self, x: &PyTensor, override_max_loops: Option<usize>) -> PyResult<(PyTensor, usize)> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, x.inner.clone());
        let (out, loops) = self
            .inner
            .forward_looped_with_overlay(&ctx, &pkt, override_max_loops, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: out }, loops))
    }
}

#[pyclass(name = "QuantizedLinearQ4_0")]
pub struct PyQuantizedLinearQ4_0 {
    inner: QuantizedLinearQ4_0,
}

#[pymethods]
impl PyQuantizedLinearQ4_0 {
    #[staticmethod]
    fn from_f32_weights(weights: Vec<f32>, out_features: usize, in_features: usize) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let qt = QuantizedTensorQ4_0::quantize_from_f32(&ctx, out_features, in_features, &weights)
            .map_err(compute_err)?;
        Ok(Self {
            inner: QuantizedLinearQ4_0 { weight: qt },
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.forward_infer(&ctx, &x.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "SwiGluExpert")]
pub struct PySwiGluExpert {
    inner: SwiGluExpert,
}

#[pymethods]
impl PySwiGluExpert {
    #[new]
    #[pyo3(signature = (d_io, d_ffn, seed=42))]
    fn new(d_io: usize, d_ffn: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SwiGluExpert::new(&ctx, d_io, d_ffn, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "LatentBottleneckProjector")]
pub struct PyLatentBottleneckProjector {
    inner: LatentBottleneckProjector,
}

#[pymethods]
impl PyLatentBottleneckProjector {
    #[new]
    #[pyo3(signature = (d_model, d_latent, use_latent_norm=true, seed=42))]
    fn new(d_model: usize, d_latent: usize, use_latent_norm: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: LatentBottleneckProjector::new(&ctx, d_model, d_latent, use_latent_norm, seed)
                .map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> f32 {
        self.inner.compression_ratio()
    }

    fn compress(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress(&ctx, &x.inner).map_err(compute_err)?,
        })
    }

    fn expand(&self, z: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.expand(&ctx, &z.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "AuxLossFreeBiasState")]
pub struct PyAuxLossFreeBiasState {
    inner: AuxLossFreeBiasState,
}

#[pymethods]
impl PyAuxLossFreeBiasState {
    #[new]
    #[pyo3(signature = (num_experts, update_rate_gamma=0.001, bias_clamp=None))]
    fn new(num_experts: usize, update_rate_gamma: f32, bias_clamp: Option<f32>) -> Self {
        Self {
            inner: AuxLossFreeBiasState::new(num_experts, update_rate_gamma, bias_clamp),
        }
    }

    fn update_from_loads(&mut self, expert_loads: Vec<usize>) {
        self.inner.update_from_loads(&expert_loads);
    }

    #[getter]
    fn biases(&self) -> Vec<f32> {
        self.inner.expert_bias.clone()
    }
}

#[pyclass(name = "AvgPoolCompressor", frozen)]
pub struct PyAvgPoolCompressor {
    inner: AvgPoolCompressor,
}

#[pymethods]
impl PyAvgPoolCompressor {
    #[new]
    fn new(window: usize) -> PyResult<Self> {
        Ok(Self {
            inner: AvgPoolCompressor::new(window).map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize {
        self.inner.compression_ratio()
    }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "SoftmaxPoolCompressor")]
pub struct PySoftmaxPoolCompressor {
    inner: SoftmaxPoolCompressor,
}

#[pymethods]
impl PySoftmaxPoolCompressor {
    #[new]
    #[pyo3(signature = (window, d_idx, seed=42))]
    fn new(window: usize, d_idx: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SoftmaxPoolCompressor::new(&ctx, window, d_idx, seed).map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize {
        self.inner.compression_ratio()
    }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "FpsL2KMeansCompressor", frozen)]
pub struct PyFpsL2KMeansCompressor {
    inner: FpsL2KMeansCompressor,
}

#[pymethods]
impl PyFpsL2KMeansCompressor {
    #[new]
    #[pyo3(signature = (block_tokens, centroids_per_block, iters=3))]
    fn new(block_tokens: usize, centroids_per_block: usize, iters: usize) -> PyResult<Self> {
        Ok(Self {
            inner: FpsL2KMeansCompressor::new(block_tokens, centroids_per_block, iters)
                .map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize {
        self.inner.compression_ratio()
    }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "StandardResidual", frozen)]
pub struct PyStandardResidual {
    inner: StandardResidual,
}

#[pymethods]
impl PyStandardResidual {
    #[new]
    fn new() -> Self {
        let _ = IdentityCompressor;
        let _ = IdentityProjector::new(1);
        Self {
            inner: StandardResidual,
        }
    }

    #[getter]
    fn connection_name(&self) -> &'static str {
        self.inner.connection_name()
    }

    fn apply_step(&self, x: &PyTensor, sublayer_out: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let st = ResidualStreamState::single(x.inner.clone());
        let merged = self
            .inner
            .merge_sublayer_output(&ctx, &st, &sublayer_out.inner)
            .map_err(compute_err)?;
        Ok(PyTensor {
            inner: self.inner.collapse_to_single(&ctx, &merged).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "TensorDataset", frozen)]
pub struct PyTensorDataset {
    inner: Arc<TensorDataset>,
}

#[pymethods]
impl PyTensorDataset {
    #[new]
    fn new(features: Vec<f32>, targets: Vec<f32>, feat_dim: usize, tgt_dim: usize) -> PyResult<Self> {
        if feat_dim == 0 || tgt_dim == 0 || features.len() % feat_dim != 0 {
            return Err(PyValueError::new_err("invalid TensorDataset dimensions"));
        }
        let n = features.len() / feat_dim;
        if targets.len() != n * tgt_dim {
            return Err(PyValueError::new_err("targets length mismatch"));
        }
        Ok(Self {
            inner: Arc::new(TensorDataset::new(features, targets, feat_dim, tgt_dim)),
        })
    }

    fn __len__(&self) -> usize {
        self.inner.len()
    }

    fn get(&self, index: usize) -> PyResult<(Vec<f32>, Vec<f32>)> {
        if index >= self.inner.len() {
            return Err(PyValueError::new_err("dataset index out of range"));
        }
        Ok(self.inner.get(index))
    }
}

#[pyclass(name = "DataLoader")]
pub struct PyDataLoader {
    inner: DataLoader,
}

#[pymethods]
impl PyDataLoader {
    #[new]
    #[pyo3(signature = (dataset, batch_size, sampler="sequential", seed=42, weights=None, num_samples=None, drop_last=false, prefetch_factor=2))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        dataset: &PyTensorDataset,
        batch_size: usize,
        sampler: &str,
        seed: u64,
        weights: Option<Vec<f64>>,
        num_samples: Option<usize>,
        drop_last: bool,
        prefetch_factor: usize,
    ) -> PyResult<Self> {
        let samp: Arc<dyn Sampler> = match sampler.to_ascii_lowercase().as_str() {
            "sequential" => Arc::new(SequentialSampler),
            "random" | "shuffle" => Arc::new(RandomSampler { seed }),
            "weighted" => {
                let w = weights.ok_or_else(|| {
                    PyValueError::new_err("weights must be provided for sampler='weighted'")
                })?;
                let ns = num_samples.unwrap_or(w.len());
                Arc::new(WeightedRandomSampler {
                    weights: w,
                    num_samples: ns,
                    seed,
                })
            }
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown sampler '{other}' (expected sequential/random/weighted)"
                )))
            }
        };
        let ds: Arc<dyn Dataset> = Arc::clone(&dataset.inner) as Arc<dyn Dataset>;
        Ok(Self {
            inner: DataLoader::new(ds, samp, batch_size, drop_last, prefetch_factor),
        })
    }

    #[pyo3(signature = (epoch=0, start_batch_idx=0))]
    fn collect_epoch<'py>(
        &self,
        py: Python<'py>,
        epoch: usize,
        start_batch_idx: usize,
    ) -> PyResult<Vec<Bound<'py, PyDict>>> {
        let iter = self.inner.iter_from(DataLoaderCursor {
            epoch,
            next_batch_idx: start_batch_idx,
        });
        let mut out = Vec::new();
        for b in iter {
            let d = PyDict::new(py);
            d.set_item("batch_idx", b.batch_idx)?;
            d.set_item("batch_size", b.batch_size)?;
            d.set_item("features", b.features)?;
            d.set_item("targets", b.targets)?;
            out.push(d);
        }
        Ok(out)
    }
}

#[pyclass(name = "VoxelRulebook")]
pub struct PyVoxelRulebook {
    inner: VoxelRulebook,
}

#[pymethods]
impl PyVoxelRulebook {
    #[staticmethod]
    fn build(coords: Vec<[i32; 4]>, kernel_size: [usize; 3]) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let inner = VoxelRulebook::build(&ctx, &coords, kernel_size).map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn n_active(&self) -> usize { self.inner.n_active }
    #[getter]
    fn total_rules(&self) -> usize { self.inner.total_rules }
}

#[pyclass(name = "SubmanifoldSparseConv3d")]
pub struct PySubmanifoldSparseConv3d {
    inner: SubmanifoldSparseConv3d,
}

#[pymethods]
impl PySubmanifoldSparseConv3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size=[3, 3, 3], with_bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: [usize; 3],
        with_bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let inner = SubmanifoldSparseConv3d::new(
            &ctx,
            in_channels,
            out_channels,
            kernel_size,
            with_bias,
            &mut rng,
        )
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    fn forward(&self, feats: &PyTensor, rulebook: &PyVoxelRulebook) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self
                .inner
                .forward_infer(&ctx, &feats.inner, &rulebook.inner)
                .map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "MoeLayer")]
pub struct PyMoeLayer {
    inner: MoeLayer,
}

#[pymethods]
impl PyMoeLayer {
    #[new]
    #[pyo3(signature = (d_model, d_ff, num_experts, seed=42))]
    fn new(d_model: usize, d_ff: usize, num_experts: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: MoeLayer::new(&ctx, d_model, d_ff, num_experts, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward_train(
        &self,
        tape: &mut PyTape,
        x: &PyTrackedTensor,
    ) -> PyResult<(PyTrackedTensor, PyTrackedTensor, Vec<PyTrackedTensor>)> {
        let mut leaves = Vec::new();
        let (out, probs) = self
            .inner
            .forward_train(&mut tape.inner, &x.inner, &mut leaves)
            .map_err(compute_err)?;
        Ok((
            PyTrackedTensor { inner: out },
            PyTrackedTensor { inner: probs },
            leaves.into_iter().map(|inner| PyTrackedTensor { inner }).collect(),
        ))
    }
}

#[pyclass(name = "SharedExpertBranch")]
pub struct PySharedExpertBranch {
    inner: SharedExpertBranch,
}

#[pymethods]
impl PySharedExpertBranch {
    #[new]
    #[pyo3(signature = (num_shared, d_model, d_ffn_shared, with_sigmoid_gate=false, seed=42))]
    fn new(
        num_shared: usize,
        d_model: usize,
        d_ffn_shared: usize,
        with_sigmoid_gate: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let _ = SwiGluExpertBank::new(&ctx, 1, d_model, d_ffn_shared, seed);
        Ok(Self {
            inner: SharedExpertBranch::new(
                &ctx,
                num_shared,
                d_model,
                d_ffn_shared,
                with_sigmoid_gate,
                seed,
            )
            .map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "HeavyKvCompressor", frozen)]
pub struct PyHeavyKvCompressor {
    inner: HeavyKvCompressor,
}

#[pymethods]
impl PyHeavyKvCompressor {
    #[new]
    #[pyo3(signature = (window, residual_blend=0.5))]
    fn new(window: usize, residual_blend: f32) -> PyResult<Self> {
        Ok(Self {
            inner: HeavyKvCompressor::new(window, residual_blend).map_err(compute_err)?,
        })
    }

    #[getter]
    fn compression_ratio(&self) -> usize { self.inner.compression_ratio() }

    fn compress_keys(&self, keys: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.compress_keys(&ctx, &keys.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "RunningNormStats")]
pub struct PyRunningNormStats {
    inner: RunningNormStats,
}

#[pymethods]
impl PyRunningNormStats {
    #[new]
    fn new(num_features: usize) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: RunningNormStats::new(&ctx, num_features).map_err(compute_err)?,
        })
    }

    #[getter]
    fn running_mean(&self) -> PyTensor { PyTensor { inner: self.inner.running_mean.clone() } }
    #[getter]
    fn running_var(&self) -> PyTensor { PyTensor { inner: self.inner.running_var.clone() } }
}

// ============================================================================
// Wave 7 Batch 7C: Granular nn sub-blocks, routers, adapters & option structs
// ============================================================================

#[pyclass(name = "LlamaBlock")]
pub struct PyLlamaBlock {
    inner: LlamaBlock,
}

#[pymethods]
impl PyLlamaBlock {
    #[new]
    #[pyo3(signature = (cfg, seed=42))]
    fn new(cfg: &PyLlamaConfig, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: LlamaBlock::new(&ctx, &cfg.inner, &mut rng).map_err(compute_err)?,
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.forward_infer(&ctx, &x.inner, 0, None).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }

    fn num_params(&self) -> usize {
        let mut out = Vec::new();
        self.inner.append_named_params(0, &mut out);
        out.len()
    }
}

#[pyclass(name = "QuantizedLlamaForCausalLM")]
pub struct PyQuantizedLlamaForCausalLM {
    inner: QuantizedLlamaForCausalLM,
}

#[pymethods]
impl PyQuantizedLlamaForCausalLM {
    #[staticmethod]
    fn load_gguf_mmap(path: &str) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let inner = QuantizedLlamaForCausalLM::load_gguf_mmap(path, &ctx)
            .map_err(|e| PyRuntimeError::new_err(format!("{e:?}")))?;
        Ok(Self { inner })
    }

    fn forward(&self, tokens: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self.inner.forward_infer(&ctx, &tokens.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }

    fn prefill(&self, prompt: &PyTensor, cache: &mut PyKvCache) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .prefill(&ctx, &prompt.inner, &mut cache.inner)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }

    fn decode_step(&self, next_token_ids: &PyTensor, cache: &mut PyKvCache) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .decode_step(&ctx, &next_token_ids.inner, &mut cache.inner)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "HNetRaggedBackbone")]
pub struct PyHNetRaggedBackbone {
    inner: HNetRaggedBackbone,
}

#[pymethods]
impl PyHNetRaggedBackbone {
    #[new]
    #[pyo3(signature = (d_main, n_heads=2, n_kv_heads=2, d_ff=None, norm_eps=1e-5, seed=42))]
    fn new(
        d_main: usize,
        n_heads: usize,
        n_kv_heads: usize,
        d_ff: Option<usize>,
        norm_eps: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let ff = d_ff.unwrap_or(d_main * 2);
        Ok(Self {
            inner: HNetRaggedBackbone::new(&ctx, d_main, n_heads, n_kv_heads, ff, norm_eps, &mut rng)
                .map_err(compute_err)?,
        })
    }

    fn forward_ragged(&self, packed: &PyTensor, cu_seqlens: Vec<i32>) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let cu = synop_compute::i32_tensor_from_slice(&ctx, &[cu_seqlens.len() as i64], &cu_seqlens)
            .map_err(compute_err)?;
        let out = self
            .inner
            .forward_ragged(&ctx, &packed.inner, &cu, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "MtpDepthHead")]
pub struct PyMtpDepthHead {
    inner: MtpDepthHead,
}

#[pymethods]
impl PyMtpDepthHead {
    #[new]
    #[pyo3(signature = (d_model, seed=42))]
    fn new(d_model: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: MtpDepthHead::new(&ctx, d_model, seed).map_err(compute_err)?,
        })
    }

    fn step(&self, h_prev: &PyTensor, tok_emb: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = self
            .inner
            .step(&ctx, &h_prev.inner, &tok_emb.inner, "", &NoopParamOverlay)
            .map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "UniversalMoeRouter")]
pub struct PyUniversalMoeRouter {
    inner: UniversalMoeRouter,
}

#[pymethods]
impl PyUniversalMoeRouter {
    #[new]
    #[pyo3(signature = (d_model, num_experts, top_k=2, affinity="softmax", norm_topk_prob=true, routed_scaling_factor=1.0, bias_gamma=0.001, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        d_model: usize,
        num_experts: usize,
        top_k: usize,
        affinity: &str,
        norm_topk_prob: bool,
        routed_scaling_factor: f32,
        bias_gamma: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let aff = match affinity.to_ascii_lowercase().as_str() {
            "softmax" => AffinityKind::Softmax,
            "sigmoid" => AffinityKind::Sigmoid,
            other => {
                return Err(PyValueError::new_err(format!(
                    "unknown affinity '{other}' (expected softmax/sigmoid)"
                )))
            }
        };
        let inner = UniversalMoeRouter::new(
            &ctx,
            d_model,
            num_experts,
            top_k,
            aff,
            RoutingSelection::StandardTopK,
            norm_topk_prob,
            routed_scaling_factor,
            MoeBalancePolicy::default(),
            MoeDispatchPolicy::Dropless,
            bias_gamma,
            seed,
        )
        .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[pyo3(signature = (x, batch_size=1))]
    fn route<'py>(&self, py: Python<'py>, x: &PyTensor, batch_size: usize) -> PyResult<Bound<'py, PyDict>> {
        let ctx = cpu_ctx()?;
        let n_tok = x.inner.dims()[0] as usize;
        let seq_len = (n_tok / batch_size.max(1)).max(1);
        let plan: MoeRoutingPlan = self
            .inner
            .route(&ctx, &x.inner, batch_size.max(1), seq_len)
            .map_err(compute_err)?;
        let telem: &MoeRoutingTelemetry = &plan.telemetry;
        let d = PyDict::new(py);
        d.set_item("num_tokens", plan.per_token_routes.len())?;
        d.set_item("top_k", self.inner.top_k)?;
        d.set_item("packed_src_tokens", plan.packed_src_tokens)?;
        d.set_item("packed_weights", plan.packed_weights)?;
        d.set_item("group_ends", plan.group_ends)?;
        d.set_item("expert_loads", telem.expert_loads.clone())?;
        d.set_item("load_cv", telem.load_cv)?;
        d.set_item("total_routed_assignments", telem.total_routed_assignments)?;
        d.set_item("dropped_assignments", telem.dropped_assignments)?;
        d.set_item("total_balance_loss", telem.total_balance_loss)?;
        Ok(d)
    }
}

#[pyclass(name = "HybridSequenceBlock")]
pub struct PyHybridSequenceBlock {
    inner: HybridSequenceBlock,
}

#[pymethods]
impl PyHybridSequenceBlock {
    #[new]
    #[pyo3(signature = (d_model, n_heads=2, d_ff=None, variant="gdn", norm_eps=1e-5, seed=42))]
    fn new(
        d_model: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        variant: &str,
        norm_eps: f32,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let var = parse_linear_attn_variant(variant)?;
        let cfg = LinearAttentionConfig::for_variant(var, d_model, n_heads);
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(LinearAttention::new(&ctx, &cfg, &mut rng).map_err(compute_err)?);
        let inner =
            HybridSequenceBlock::new(&ctx, mixer, d_ff.unwrap_or(d_model * 2), norm_eps, &mut rng)
                .map_err(compute_err)?;
        Ok(Self { inner })
    }

    #[getter]
    fn mixer_kind(&self) -> String {
        let mk: SequenceMixerKind = self.inner.mixer_kind();
        format!("{mk:?}")
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, x.inner.clone());
        let out_pkt = self
            .inner
            .forward_ports(&ctx, &pkt)
            .map_err(compute_err)?;
        let out = out_pkt
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| PyRuntimeError::new_err("HybridSequenceBlock missing output port"))?;
        Ok(PyTensor { inner: out.clone() })
    }
}

#[pyclass(name = "ResidualBlock")]
pub struct PyResidualBlock {
    inner: ResidualBlock,
}

#[pymethods]
impl PyResidualBlock {
    #[new]
    #[pyo3(signature = (dim, seed=42))]
    fn new(dim: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Linear::new(&ctx, dim, dim, &mut rng).map_err(compute_err)?;
        Ok(Self { inner: ResidualBlock { inner: Box::new(lin) } })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let out = UnaryModule::forward_infer(&self.inner, &ctx, &x.inner).map_err(compute_err)?;
        Ok(PyTensor { inner: out })
    }
}

#[pyclass(name = "UnaryPortAdapter")]
pub struct PyUnaryPortAdapter {
    inner: UnaryPortAdapter,
}

#[pymethods]
impl PyUnaryPortAdapter {
    #[new]
    #[pyo3(signature = (in_features, out_features, seed=42))]
    fn new(in_features: usize, out_features: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let lin = Arc::new(Linear::new(&ctx, in_features, out_features, &mut rng).map_err(compute_err)?);
        Ok(Self {
            inner: UnaryPortAdapter::new(lin),
        })
    }

    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_INPUT, x.inner.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| PyRuntimeError::new_err("missing output port"))?;
        Ok(PyTensor { inner: y.clone() })
    }
}

#[pyclass(name = "PortCrossFusionBlock")]
pub struct PyPortCrossFusionBlock {
    inner: PortCrossFusionBlock,
}

#[pymethods]
impl PyPortCrossFusionBlock {
    #[new]
    #[pyo3(signature = (d_hidden, d_cond, d_out, seed=42))]
    fn new(d_hidden: usize, d_cond: usize, d_out: usize, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let h_proj = Linear::new(&ctx, d_hidden, d_out, &mut rng).map_err(compute_err)?;
        let c_proj = Linear::new(&ctx, d_cond, d_out, &mut rng).map_err(compute_err)?;
        let o_proj = Linear::new(&ctx, d_out, d_out, &mut rng).map_err(compute_err)?;
        Ok(Self {
            inner: PortCrossFusionBlock::new(
                h_proj,
                c_proj,
                o_proj,
                TensorPacket::PORT_HIDDEN,
                TensorPacket::PORT_COND,
                TensorPacket::PORT_OUTPUT,
            ),
        })
    }

    fn forward(&self, hidden: &PyTensor, cond: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let mut pkt = TensorPacket::new();
        pkt.insert(TensorPacket::PORT_HIDDEN, hidden.inner.clone());
        pkt.insert(TensorPacket::PORT_COND, cond.inner.clone());
        let out = self.inner.forward_ports(&ctx, &pkt).map_err(compute_err)?;
        let y = out
            .get(TensorPacket::PORT_OUTPUT)
            .ok_or_else(|| PyRuntimeError::new_err("missing output port"))?;
        Ok(PyTensor { inner: y.clone() })
    }
}

#[pyclass(name = "LutTokenCanonicalizer")]
pub struct PyLutTokenCanonicalizer {
    inner: LutTokenCanonicalizer,
}

#[pymethods]
impl PyLutTokenCanonicalizer {
    #[staticmethod]
    fn from_vocab_surfaces(surfaces: Vec<String>) -> Self {
        let refs: Vec<&str> = surfaces.iter().map(String::as_str).collect();
        Self { inner: LutTokenCanonicalizer::from_vocab_surfaces(&refs) }
    }

    #[staticmethod]
    fn identity(vocab_size: usize) -> Self {
        Self { inner: LutTokenCanonicalizer::identity(vocab_size) }
    }

    #[getter]
    fn unique_canonical_count(&self) -> usize {
        self.inner.unique_canonical_count()
    }

    fn canonicalize_ids(&self, raw_ids: Vec<u32>) -> Vec<u32> {
        TokenCanonicalizer::canonicalize_ids(&self.inner, &raw_ids)
    }
}

#[pyclass(name = "NoiseInjectionConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyNoiseInjectionConfig {
    inner: NoiseInjectionConfig,
}

#[pymethods]
impl PyNoiseInjectionConfig {
    #[new]
    #[pyo3(signature = (noise_offset=0.0, input_perturbation=0.0))]
    fn new(noise_offset: f32, input_perturbation: f32) -> Self {
        Self { inner: NoiseInjectionConfig { noise_offset, input_perturbation } }
    }
    #[getter]
    fn noise_offset(&self) -> f32 { self.inner.noise_offset }
    #[getter]
    fn input_perturbation(&self) -> f32 { self.inner.input_perturbation }
}

#[pyclass(name = "FlowChurnConfig", frozen)]
#[derive(Clone, Copy)]
pub struct PyFlowChurnConfig {
    inner: FlowChurnConfig,
}

#[pymethods]
impl PyFlowChurnConfig {
    #[new]
    #[pyo3(signature = (s_churn=0.0, s_tmin=0.0, s_tmax=f32::INFINITY, s_noise=1.0))]
    fn new(s_churn: f32, s_tmin: f32, s_tmax: f32, s_noise: f32) -> Self {
        Self { inner: FlowChurnConfig { s_churn, s_tmin, s_tmax, s_noise } }
    }
    #[getter]
    fn s_churn(&self) -> f32 { self.inner.s_churn }
    #[getter]
    fn s_tmin(&self) -> f32 { self.inner.s_tmin }
    #[getter]
    fn s_tmax(&self) -> f32 { self.inner.s_tmax }
    #[getter]
    fn s_noise(&self) -> f32 { self.inner.s_noise }
}

#[pyclass(name = "DiffusionStepOptions", frozen)]
#[derive(Clone, Copy)]
pub struct PyDiffusionStepOptions {
    inner: DiffusionStepOptions,
}

#[pymethods]
impl PyDiffusionStepOptions {
    #[new]
    #[pyo3(signature = (prediction_type="epsilon", variance_type="fixed_small", clip_sample=None, dynamic_thresholding_ratio=None, num_inference_steps=50))]
    fn new(
        prediction_type: &str,
        variance_type: &str,
        clip_sample: Option<f32>,
        dynamic_thresholding_ratio: Option<f32>,
        num_inference_steps: usize,
    ) -> PyResult<Self> {
        let pt = match prediction_type.to_ascii_lowercase().as_str() {
            "epsilon" => PredictionType::Epsilon,
            "sample" => PredictionType::Sample,
            "v_prediction" | "v" => PredictionType::VPrediction,
            other => return Err(PyValueError::new_err(format!("unknown PredictionType '{other}'"))),
        };
        let vt = match variance_type.to_ascii_lowercase().as_str() {
            "fixed_small" => VarianceType::FixedSmall,
            "fixed_large" => VarianceType::FixedLarge,
            other => return Err(PyValueError::new_err(format!("unknown VarianceType '{other}'"))),
        };
        Ok(Self {
            inner: DiffusionStepOptions {
                prediction_type: pt,
                variance_type: vt,
                clip_sample,
                dynamic_thresholding_ratio,
                flow_churn: FlowChurnConfig::default(),
                num_inference_steps,
            },
        })
    }

    #[getter]
    fn prediction_type(&self) -> String { format!("{:?}", self.inner.prediction_type) }
    #[getter]
    fn variance_type(&self) -> String { format!("{:?}", self.inner.variance_type) }
    #[getter]
    fn num_inference_steps(&self) -> usize { self.inner.num_inference_steps }
}

/// Wave 7 Batch 7C: Enumerate all NN mode/schedule/variant enums & compile-time type anchors.
#[pyfunction]
fn nn_enum_catalog<'py>(py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
    let d = PyDict::new(py);
    d.set_item("exec_modes", vec![format!("{:?}", ExecMode::Train), format!("{:?}", ExecMode::Eval)])?;
    d.set_item("drafter_kinds", vec![
        format!("{:?}", DrafterKind::MtpChain),
        format!("{:?}", DrafterKind::DFlashBlockDiffusion),
        format!("{:?}", DrafterKind::DSparkConfidence),
    ])?;
    d.set_item("sparse_attention_variants", vec![
        format!("{:?}", SparseAttentionVariant::Msa2),
        format!("{:?}", SparseAttentionVariant::Dsa),
        format!("{:?}", SparseAttentionVariant::Csa),
        format!("{:?}", SparseAttentionVariant::Hca),
        format!("{:?}", SparseAttentionVariant::Qsa),
        format!("{:?}", SparseAttentionVariant::GatedMla),
    ])?;
    d.set_item("token_drop_policies", vec![
        format!("{:?}", TokenDropPolicy::FirstCome),
        format!("{:?}", TokenDropPolicy::HighestProb),
    ])?;
    d.set_item("ports", vec![
        PORT_AUX_KL_LOSS,
        PORT_LOOKAHEAD_HIDDEN,
        PORT_PRECOMPUTED_TOPK,
        PORT_SELECTED_TOPK,
    ])?;
    let _: Option<(
        AttentionProjectionKind,
        DiscreteNoiseSchedule,
        ForwardCtx,
        LayerKvCache,
        MoeExpert,
        NoiseScheduleKind,
        QuantizedLlamaBlock,
        RemaskPolicy,
        TiDarDualStepOutcome,
        TiDarJointLossReport,
        UnmaskStepOutcome,
        BatchPrefetchIter,
        &'static dyn Module,
        &'static dyn ParamOverlay,
    )> = None;
    Ok(d)
}

pub fn register_nn_module(py: Python<'_>, parent: &Bound<'_, PyModule>) -> PyResult<()> {
    let m = PyModule::new(py, "nn")?;
    m.add("PORT_AUX_KL_LOSS", PORT_AUX_KL_LOSS)?;
    m.add("PORT_LOOKAHEAD_HIDDEN", PORT_LOOKAHEAD_HIDDEN)?;
    m.add("PORT_PRECOMPUTED_TOPK", PORT_PRECOMPUTED_TOPK)?;
    m.add("PORT_SELECTED_TOPK", PORT_SELECTED_TOPK)?;
    m.add_function(wrap_pyfunction!(join_param_path, &m)?)?;
    m.add_function(wrap_pyfunction!(nn_enum_catalog, &m)?)?;
    m.add_class::<PyLlamaBlock>()?;
    m.add_class::<PyQuantizedLlamaForCausalLM>()?;
    m.add_class::<PyHNetRaggedBackbone>()?;
    m.add_class::<PyMtpDepthHead>()?;
    m.add_class::<PyUniversalMoeRouter>()?;
    m.add_class::<PyHybridSequenceBlock>()?;
    m.add_class::<PyResidualBlock>()?;
    m.add_class::<PyUnaryPortAdapter>()?;
    m.add_class::<PyPortCrossFusionBlock>()?;
    m.add_class::<PyLutTokenCanonicalizer>()?;
    m.add_class::<PyNoiseInjectionConfig>()?;
    m.add_class::<PyFlowChurnConfig>()?;
    m.add_class::<PyDiffusionStepOptions>()?;
    m.add_class::<PyVoxelRulebook>()?;
    m.add_class::<PySubmanifoldSparseConv3d>()?;
    m.add_class::<PyMoeLayer>()?;
    m.add_class::<PySharedExpertBranch>()?;
    m.add_class::<PyHeavyKvCompressor>()?;
    m.add_class::<PyRunningNormStats>()?;
    m.add_class::<PyGruCell>()?;
    m.add_class::<PyLstmCell>()?;
    m.add_class::<PyLoopedTransformerBlock>()?;
    m.add_class::<PyQuantizedLinearQ4_0>()?;
    m.add_class::<PySwiGluExpert>()?;
    m.add_class::<PyLatentBottleneckProjector>()?;
    m.add_class::<PyAuxLossFreeBiasState>()?;
    m.add_class::<PyAvgPoolCompressor>()?;
    m.add_class::<PySoftmaxPoolCompressor>()?;
    m.add_class::<PyFpsL2KMeansCompressor>()?;
    m.add_class::<PyStandardResidual>()?;
    m.add_class::<PyTensorDataset>()?;
    m.add_class::<PyDataLoader>()?;
    m.add_class::<PyDeformConv2d>()?;
    m.add_class::<PySpectralConv1d>()?;
    m.add_class::<PySpectralConv2d>()?;
    m.add_class::<PyEquivariantTpLayer>()?;
    m.add_class::<PyAelifSpikingBlock>()?;
    m.add_class::<PyMpnnEdgeConv>()?;
    m.add_class::<PyRGcnConv>()?;
    m.add_class::<PyGlobalGraphPool>()?;
    m.add_class::<PyMultiHeadNgramHasher>()?;
    m.add_class::<PyDynamicChunkRouter>()?;
    m.add_class::<PyHardwareAwareConfidenceScheduler>()?;
    m.add_class::<PyHyperConnection>()?;
    m.add_class::<PyGatedResidualConnection>()?;
    m.add_class::<PyAttentionResidualConnection>()?;
    // Core & spatial
    m.add_class::<PyLinear>()?;
    m.add_class::<PyEmbedding>()?;
    m.add_class::<PyRmsNorm>()?;
    m.add_class::<PyLayerNorm>()?;
    m.add_class::<PyGroupNorm>()?;
    m.add_class::<PyBatchNorm1d>()?;
    m.add_class::<PyBatchNorm2d>()?;
    m.add_class::<PyInstanceNorm2d>()?;
    m.add_class::<PyConv1d>()?;
    m.add_class::<PyConv2d>()?;
    m.add_class::<PyConv3d>()?;
    m.add_class::<PyConvTranspose2d>()?;
    m.add_class::<PyMaxPool2d>()?;
    m.add_class::<PyAvgPool2d>()?;
    m.add_class::<PyAdaptiveAvgPool2d>()?;
    m.add_class::<PyUpsample2d>()?;
    m.add_class::<PyPixelShuffle>()?;
    m.add_class::<PyPixelUnshuffle>()?;
    m.add_class::<PyPad2d>()?;
    m.add_class::<PyDropout>()?;
    m.add_class::<PyDropout2d>()?;
    m.add_class::<PyDropPath>()?;
    m.add_class::<PyPReLU>()?;
    m.add_class::<PyFlatten>()?;
    // Residual highways & Birkhoff
    m.add_function(wrap_pyfunction!(build_helmert_basis, &m)?)?;
    m.add_class::<PyRaonHelmertRadialProjector>()?;
    m.add_class::<PySinkhornKnoppProjector>()?;
    m.add_class::<PyManifoldHyperConnection>()?;
    // Attention, MoE, LLM, SSM, Engram, HNet, Scientific
    m.add_class::<PyMultiHeadAttention>()?;
    m.add_class::<PyUniversalAttention>()?;
    m.add_class::<PySparseAttentionBlock>()?;
    m.add_class::<PyLinearAttention>()?;
    m.add_class::<PyUniversalMoeBlock>()?;
    m.add_class::<PyLlamaConfig>()?;
    m.add_class::<PyKvCache>()?;
    m.add_class::<PyLlamaForCausalLM>()?;
    m.add_class::<PySsmBlock>()?;
    m.add_class::<PyEngramMemoryBlock>()?;
    m.add_class::<PyHNetBlock>()?;
    m.add_class::<PyFno2dBlock>()?;
    m.add_class::<PyTttLinearBlock>()?;
    // Diffusion & Discrete Diffusion
    m.add_class::<PyNoiseFlowScheduler>()?;
    m.add_class::<PyConditionedDiTBlock>()?;
    m.add_class::<PyDiscreteDiffusionScheduler>()?;
    // Speculative drafters
    m.add_class::<PyMtpModuleChain>()?;
    m.add_class::<PyDFlashBlockDiffusionDrafter>()?;
    m.add_class::<PyDSparkConfidenceDrafter>()?;
    // GNN
    m.add_class::<PyGraphBatch>()?;
    m.add_class::<PyGcnConv>()?;
    m.add_class::<PyGatV2Conv>()?;
    m.add_class::<PyGraphSageConv>()?;
    m.add_class::<PyGinConv>()?;
    m.add_class::<PyGraphTransformerGpsBlock>()?;
    // SNN
    m.add_class::<PyLifNeuron>()?;
    m.add_class::<PyPlifNeuron>()?;
    m.add_class::<PyAlifNeuron>()?;
    m.add_class::<PyAelifNeuron>()?;
    m.add_class::<PyIzhikevichNeuron>()?;
    m.add_class::<PySpikformerBlock>()?;
    m.add_class::<PyBitPackedSpikeLinear>()?;
    m.add_class::<PyEpropLinear>()?;
    m.add_class::<PyStdpSynapse>()?;
    // Embodied / World
    m.add_class::<PyActionConditionedDynamics>()?;
    m.add_class::<PyContinuousActionHead>()?;
    // Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
    m.add_class::<PySwinWindowAttention>()?;
    m.add_class::<PyAxialAttention>()?;
    m.add_class::<PyMMDiTBlock>()?;
    m.add_class::<PyAudioVisualSyncBlock>()?;
    m.add_class::<PyCausalConv3d>()?;
    m.add_class::<PyConvTranspose1d>()?;
    m.add_class::<PySnakeActivation>()?;
    m.add_class::<PyTriangleAttention>()?;
    m.add_class::<PyTriangleMultiplicativeUpdate>()?;
    m.add_class::<PyInvariantPointAttention>()?;
    parent.add_submodule(&m)?;
    Ok(())
}

// ============================================================================
// Generalized Spatial, Multimodal Generation & 3D Geometric/Bio Attention
// ============================================================================

#[pyclass(name = "SwinWindowAttention")]
pub struct PySwinWindowAttention {
    inner: SwinWindowAttention,
}
#[pymethods]
impl PySwinWindowAttention {
    #[new]
    #[pyo3(signature = (d_model, n_heads, window_size, shift_size=0, seed=42))]
    fn new(
        d_model: usize,
        n_heads: usize,
        window_size: usize,
        shift_size: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: SwinWindowAttention::new(&ctx, d_model, n_heads, window_size, shift_size, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "AxialAttention")]
pub struct PyAxialAttention {
    inner: AxialAttention,
}
#[pymethods]
impl PyAxialAttention {
    #[new]
    #[pyo3(signature = (d_model, n_heads, include_time_axis=false, causal_time=false, seed=42))]
    fn new(
        d_model: usize,
        n_heads: usize,
        include_time_axis: bool,
        causal_time: bool,
        seed: u64,
    ) -> PyResult<Self> {
        if n_heads == 0 || d_model % n_heads != 0 {
            return Err(PyValueError::new_err("d_model must be divisible by n_heads > 0"));
        }
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = AxialAttentionConfig {
            d_model,
            n_heads,
            head_dim: d_model / n_heads,
            include_time_axis,
            causal_time,
            qk_norm: true,
            use_bias: true,
            residual: true,
        };
        Ok(Self {
            inner: AxialAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward_2d(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_2d(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
    fn forward_3d(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward_3d(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "MMDiTBlock")]
pub struct PyMMDiTBlock {
    inner: MMDiTBlock,
}
#[pymethods]
impl PyMMDiTBlock {
    #[new]
    #[pyo3(signature = (d_model, d_cond, n_heads, d_ff=None, qk_norm=true, seed=42))]
    fn new(
        d_model: usize,
        d_cond: usize,
        n_heads: usize,
        d_ff: Option<usize>,
        qk_norm: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = MMDiTConfig {
            d_model,
            d_cond,
            n_heads,
            d_ff: d_ff.unwrap_or(d_model * 4),
            qk_norm,
            norm_eps: 1e-6,
        };
        Ok(Self {
            inner: MMDiTBlock::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward(&self, stream_a: &PyTensor, stream_b: &PyTensor, cond: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (ya, yb) = self
            .inner
            .forward(&ctx, &stream_a.inner, &stream_b.inner, &cond.inner)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: ya }, PyTensor { inner: yb }))
    }
}

#[pyclass(name = "AudioVisualSyncBlock")]
pub struct PyAudioVisualSyncBlock {
    inner: AudioVisualSyncBlock,
}
#[pymethods]
impl PyAudioVisualSyncBlock {
    #[new]
    #[pyo3(signature = (d_model, n_heads, temporal_sigma=0.25, seed=42))]
    fn new(d_model: usize, n_heads: usize, temporal_sigma: f32, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: AudioVisualSyncBlock::new(&ctx, d_model, n_heads, temporal_sigma, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, video: &PyTensor, audio: &PyTensor) -> PyResult<(PyTensor, PyTensor)> {
        let ctx = cpu_ctx()?;
        let (yv, ya) = self
            .inner
            .forward(&ctx, &video.inner, &audio.inner)
            .map_err(compute_err)?;
        Ok((PyTensor { inner: yv }, PyTensor { inner: ya }))
    }
}

#[pyclass(name = "CausalConv3d")]
pub struct PyCausalConv3d {
    inner: CausalConv3d,
}
#[pymethods]
impl PyCausalConv3d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=(1,1,1), spatial_padding=(0,0), bias=true, seed=42))]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: (usize, usize, usize),
        stride: (usize, usize, usize),
        spatial_padding: (usize, usize),
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: CausalConv3d::new(
                &ctx,
                in_channels,
                out_channels,
                [kernel_size.0, kernel_size.1, kernel_size.2],
                [stride.0, stride.1, stride.2],
                [spatial_padding.0, spatial_padding.1],
                bias,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "ConvTranspose1d")]
pub struct PyConvTranspose1d {
    inner: ConvTranspose1d,
}
#[pymethods]
impl PyConvTranspose1d {
    #[new]
    #[pyo3(signature = (in_channels, out_channels, kernel_size, stride=1, padding=0, output_padding=0, bias=true, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
        output_padding: usize,
        bias: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        Ok(Self {
            inner: ConvTranspose1d::new(
                &ctx,
                in_channels,
                out_channels,
                kernel_size,
                stride,
                padding,
                output_padding,
                bias,
                &mut rng,
            )
            .map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "SnakeActivation")]
pub struct PySnakeActivation {
    inner: SnakeActivation,
}
#[pymethods]
impl PySnakeActivation {
    #[new]
    fn new(channels: usize) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        Ok(Self {
            inner: SnakeActivation::new(&ctx, channels).map_err(compute_err)?,
        })
    }
    fn forward(&self, x: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &x.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "TriangleAttention")]
pub struct PyTriangleAttention {
    inner: TriangleAttention,
}
#[pymethods]
impl PyTriangleAttention {
    #[new]
    #[pyo3(signature = (c_z, c_hidden, n_heads, ending_node=false, seed=42))]
    fn new(
        c_z: usize,
        c_hidden: usize,
        n_heads: usize,
        ending_node: bool,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let axis = if ending_node {
            TriangleAttnAxis::EndingNode
        } else {
            TriangleAttnAxis::StartingNode
        };
        Ok(Self {
            inner: TriangleAttention::new(&ctx, c_z, c_hidden, n_heads, axis, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, z: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &z.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "TriangleMultiplicativeUpdate")]
pub struct PyTriangleMultiplicativeUpdate {
    inner: TriangleMultiplicativeUpdate,
}
#[pymethods]
impl PyTriangleMultiplicativeUpdate {
    #[new]
    #[pyo3(signature = (c_z, c_hidden, incoming=false, seed=42))]
    fn new(c_z: usize, c_hidden: usize, incoming: bool, seed: u64) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let dir = if incoming {
            TriangleDirection::Incoming
        } else {
            TriangleDirection::Outgoing
        };
        Ok(Self {
            inner: TriangleMultiplicativeUpdate::new(&ctx, c_z, c_hidden, dir, &mut rng)
                .map_err(compute_err)?,
        })
    }
    fn forward(&self, z: &PyTensor) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        Ok(PyTensor {
            inner: self.inner.forward(&ctx, &z.inner).map_err(compute_err)?,
        })
    }
}

#[pyclass(name = "InvariantPointAttention")]
pub struct PyInvariantPointAttention {
    inner: InvariantPointAttention,
}
#[pymethods]
impl PyInvariantPointAttention {
    #[new]
    #[pyo3(signature = (c_s, c_z, c_hidden, n_heads, n_qk_points=4, n_v_points=4, seed=42))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        c_s: usize,
        c_z: usize,
        c_hidden: usize,
        n_heads: usize,
        n_qk_points: usize,
        n_v_points: usize,
        seed: u64,
    ) -> PyResult<Self> {
        let ctx = cpu_ctx()?;
        let mut rng = SplitMix64::new(seed);
        let cfg = IpaConfig {
            c_s,
            c_z,
            c_hidden,
            n_heads,
            n_qk_points,
            n_v_points,
        };
        Ok(Self {
            inner: InvariantPointAttention::new(&ctx, cfg, &mut rng).map_err(compute_err)?,
        })
    }
    fn forward(
        &self,
        s: &PyTensor,
        z: &PyTensor,
        quats: &PyTensor,
        trans: &PyTensor,
    ) -> PyResult<PyTensor> {
        let ctx = cpu_ctx()?;
        let qv = quats.inner.to_f32_vec(&ctx).map_err(compute_err)?;
        let tv = trans.inner.to_f32_vec(&ctx).map_err(compute_err)?;
        let n = s.inner.dims()[0];
        if qv.len() != n * 4 || tv.len() != n * 3 {
            return Err(PyValueError::new_err("IPA expects quats [N, 4] and trans [N, 3]"));
        }
        let mut rot = Vec::with_capacity(n);
        let mut tr = Vec::with_capacity(n);
        for i in 0..n {
            rot.push(Rigid3D::rot_from_quat([qv[i * 4], qv[i * 4 + 1], qv[i * 4 + 2], qv[i * 4 + 3]]));
            tr.push([tv[i * 3], tv[i * 3 + 1], tv[i * 3 + 2]]);
        }
        let frames = Rigid3D { rot, trans: tr };
        Ok(PyTensor {
            inner: self
                .inner
                .forward(&ctx, &s.inner, &z.inner, &frames)
                .map_err(compute_err)?,
        })
    }
}
