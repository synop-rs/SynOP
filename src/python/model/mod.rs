//! Layer 4 (`synop-model`) PyO3 bindings exposed as `synop._core.model`:
//! - Universal HF config & 31-family `ArchitectureRegistry` (`HfConfig`, `BuiltArchitecture`)
//! - Pure-Rust multilingual `Tokenizer` (Byte-Level BPE / SentencePiece Unigram / WordPiece)
//! - Multimodal `ModalityHash` (BLAKE2b-256), GATE-07 FP32 checks, and `ActionSafetyBounds`
//! - Precision SSOT (`PrecisionScope` derived from Layer 0 `AccumulationPolicyTable`)

mod arch;
mod tokenizer;
mod state;
mod weights;

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;

use synop_model::{ModalityKind, ModelError, NetRole, QuantRecipePreset};

pub use arch::{
    PyArchitectureRegistry,
    PyBuiltArchitecture,
    PyEncoderProjectorBridge,
    PyHfConfig,
    PyModelGraphBuilder,
};
pub use tokenizer::{
    PyActionSafetyBounds,
    PyByteLevelBpeTokenizer,
    PyModalityCodecRegistry,
    PyModalityPayload,
    PyModalitySpanHeader,
    PyTokenizer,
    PyTokenizerRegistry,
    PyUnigramTokenizer,
    PyWordPieceTokenizer,
};
pub use state::{
    PyAdapterLayerWeights,
    PyKvCachePrecisionSpec,
    PyModelStateContainer,
    PyPrecisionMapManager,
    PyQatStePolicy,
};
pub use weights::{
    PyAdapterBank,
    PyBoundModelRuntime,
    PyParamTransform,
    PyPathGlobMatcher,
    PyShardedWeightManifest,
    PyWeightBank,
    PyWeightKeyMapper,
};
use arch::{inspect_architecture_topology};
use tokenizer::{gpt2_byte_to_unicode, modality_hash, modality_requires_fp32_coords};
use state::{all_quant_recipe_presets, precision_scope_from_dtype};
use weights::{blake2b_256, inspect_weight_source_bytes, list_builtin_recipe_specs, parse_json_kind};

pub(super) fn model_err(e: ModelError) -> PyErr {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::Fp32CoordPinViolation { .. } => PyValueError::new_err(format!("{e:?}")),
        _ => PyRuntimeError::new_err(format!("{e:?}")),
    }
}

pub(super) fn parse_net_role(name: &str) -> PyResult<NetRole> {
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

pub(super) fn parse_quant_preset(name: &str) -> PyResult<QuantRecipePreset> {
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

pub(super) fn parse_modality_kind(name: &str) -> PyResult<ModalityKind> {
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
