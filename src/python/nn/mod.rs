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

mod blocks_data;
mod core_layers;
mod diffusion_spec;
mod embodied_spatial;
mod gnn_snn;
mod multimodal_3d;
mod multimodal_deform;
mod sequence;
mod subblocks;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_compute::{ComputeError, SpikeResetMode, SurrogateGradKind};
use synop_nn::{
    LinearAttentionVariant, PORT_AUX_KL_LOSS, PORT_LOOKAHEAD_HIDDEN, PORT_PRECOMPUTED_TOPK,
    PORT_SELECTED_TOPK,
};
use synop_tensor::ScatterReduceOp;

use blocks_data::join_param_path;
use core_layers::build_helmert_basis;
use subblocks::nn_enum_catalog;

pub use blocks_data::{
    PyAuxLossFreeBiasState, PyAvgPoolCompressor, PyDataLoader, PyFpsL2KMeansCompressor,
    PyGruCell, PyHeavyKvCompressor, PyLatentBottleneckProjector, PyLoopedTransformerBlock,
    PyLstmCell, PyMoeLayer, PyQuantizedLinearQ4_0, PyRunningNormStats, PySharedExpertBranch,
    PySoftmaxPoolCompressor, PyStandardResidual, PySubmanifoldSparseConv3d, PySwiGluExpert,
    PyTensorDataset, PyVoxelRulebook,
};
pub use core_layers::{
    PyAdaptiveAvgPool2d, PyAvgPool2d, PyBatchNorm1d, PyBatchNorm2d, PyConv1d, PyConv2d, PyConv3d,
    PyConvTranspose2d, PyDropPath, PyDropout, PyDropout2d, PyEmbedding, PyFlatten, PyGroupNorm,
    PyInstanceNorm2d, PyLayerNorm, PyLinear, PyManifoldHyperConnection, PyMaxPool2d, PyPReLU,
    PyPad2d, PyPixelShuffle, PyPixelUnshuffle, PyRaonHelmertRadialProjector, PyRmsNorm,
    PySinkhornKnoppProjector, PyUpsample2d,
};
pub use diffusion_spec::{
    PyConditionedDiTBlock, PyDFlashBlockDiffusionDrafter, PyDSparkConfidenceDrafter,
    PyDiscreteDiffusionScheduler, PyMtpModuleChain, PyNoiseFlowScheduler,
};
pub use embodied_spatial::{
    PyActionConditionedDynamics, PyAelifSpikingBlock, PyAttentionResidualConnection,
    PyContinuousActionHead, PyDeformConv2d, PyDynamicChunkRouter, PyEquivariantTpLayer,
    PyGatedResidualConnection, PyGlobalGraphPool, PyHardwareAwareConfidenceScheduler,
    PyHyperConnection, PyMpnnEdgeConv, PyMultiHeadNgramHasher, PyRGcnConv, PySpectralConv1d,
    PySpectralConv2d,
};
pub use gnn_snn::{
    PyAelifNeuron, PyAlifNeuron, PyBitPackedSpikeLinear, PyEpropLinear, PyGatV2Conv, PyGcnConv,
    PyGinConv, PyGraphBatch, PyGraphSageConv, PyGraphTransformerGpsBlock, PyIzhikevichNeuron,
    PyLifNeuron, PyPlifNeuron, PySpikformerBlock, PyStdpSynapse,
};
pub use multimodal_3d::{
    PyAudioVisualSyncBlock, PyAxialAttention, PyCausalConv3d, PyConvTranspose1d,
    PyInvariantPointAttention, PyMMDiTBlock, PySnakeActivation, PySwinWindowAttention,
    PyTriangleAttention, PyTriangleMultiplicativeUpdate,
};
pub use multimodal_deform::{
    PyConvTranspose3d, PyMultiScaleDeformableAttention, PyPatchEmbed3d,
    PySinusoidalTimestepEmbed, PyUnpatchify3d,
};
use multimodal_deform::{cfg_combine, fape_loss};
pub use sequence::{
    PyEngramMemoryBlock, PyFno2dBlock, PyHNetBlock, PyKvCache, PyLinearAttention, PyLlamaConfig,
    PyLlamaForCausalLM, PyMultiHeadAttention, PySparseAttentionBlock, PySsmBlock,
    PyTttLinearBlock, PyUniversalAttention, PyUniversalMoeBlock,
};
pub use subblocks::{
    PyDiffusionStepOptions, PyFlowChurnConfig, PyHNetRaggedBackbone, PyHybridSequenceBlock,
    PyLlamaBlock, PyLutTokenCanonicalizer, PyMtpDepthHead, PyNoiseInjectionConfig,
    PyPortCrossFusionBlock, PyQuantizedLlamaForCausalLM, PyResidualBlock, PyUnaryPortAdapter,
    PyUniversalMoeRouter,
};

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
    m.add_class::<PyMultiScaleDeformableAttention>()?;
    m.add_class::<PyConvTranspose3d>()?;
    m.add_class::<PyPatchEmbed3d>()?;
    m.add_class::<PyUnpatchify3d>()?;
    m.add_class::<PySinusoidalTimestepEmbed>()?;
    m.add_function(wrap_pyfunction!(cfg_combine, &m)?)?;
    m.add_function(wrap_pyfunction!(fape_loss, &m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_spec::dloop_stage_confidence, &m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_spec::rtc_blend_prefix_inpaint, &m)?)?;
    m.add_function(wrap_pyfunction!(diffusion_spec::latent_cycle_shift_frames, &m)?)?;
    parent.add_submodule(&m)?;
    Ok(())
}
