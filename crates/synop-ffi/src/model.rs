//! Pure C99 ABI (`extern "C"`) bindings for SynOP Layer 4 Model Organization & Runtime State
//! (`synop-model`, 138/138 `pub use` parity).
//!
//! Exposes:
//! - Universal HuggingFace config parsing (`HfConfig`) & 31-family `ArchitectureRegistry` + `BuiltArchitecture`
//! - Weight & Adapter lifecycle (`WeightBank`, `AdapterLayerWeights`, `AdapterBank`, `BoundModelRuntime`, `WeightKeyMapper`, `ShardedWeightManifest`)
//! - Unified 4-domain precision SSOT (`PrecisionMapManager`, `PrecisionScope`, `QatStePolicy`, `KvCachePrecisionSpec`)
//! - Pure functional CoW `ModelStateContainer` (`StateBank`) with all non-training runtime slots & O(1) `fork_branch`
//! - Pure-Rust multilingual tokenizers (`TokenizerLoader`, `TokenizerRegistry`, `ByteLevelBpeTokenizer`, `WordPieceTokenizer`, `UnigramTokenizer`, `gpt2_byte_to_unicode`)
//! - Multimodal routing & safety (`ModalityHash` BLAKE2b-256, `Blake2b256`, GATE-07 FP32 checks, `ActionSafetyBounds`, `ModalityPayload`, `ModalityCodecRegistry`, `ModalitySpanHeader`, `EncoderProjectorBridge`)
//! - Composable `ModelGraphBuilder`, `PathGlobMatcher`, `ParamTransform`, `JsonValue`, weight source inspection, and full 138-symbol `SynopModelArchitectureCatalog`.

use core::ffi::{c_char, CStr};
use core::ptr::NonNull;
use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use synop_compute::DenseTensor;
use synop_dtype::{ScalarDType, StorageFormat};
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
    SpikingStateSlot, SsmRecurrentState, StateBank, StateBranchId, StateEpochStamp,
    StateForkPolicy, StateSlotId, StateSlotKey, SubnetDescriptor, SurrogateKind, TiDARRecipe,
    TokenizerBackend, TokenizerLoader, TokenizerRegistry, TopologyEdge, TttTitansRecipe,
    UnigramTokenizer, WeightBank, WeightBufferBinder, WeightBufferView, WeightKeyMapper,
    WeightKeyRule, WeightShardEntry, WeightSource, WeightSourceLoader, WeightSourceRegistry,
    WordPieceTokenizer, WorldLatentSlot, WorldModelRecipe,
};
use synop_nn::TensorPacket;

use crate::firewall::{
    ffi_guard, map_compute_err, require_non_null, require_non_null_mut, require_slice,
    require_slice_mut, FfiResult, SynopStatus, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG,
    SYNOP_ERR_NON_FINITE, SYNOP_ERR_NULL_POINTER,
};
use crate::foundation::parse_dtype;
use crate::{cpu_ctx, SynopTensorHandle};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
fn map_model_err(e: ModelError) -> (SynopStatus, String) {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::DuplicateNetRole(_)
        | ModelError::UnknownNetRole(_)
        | ModelError::UnknownParamPath(_)
        | ModelError::UnknownParamPathId(_)
        | ModelError::Fp32CoordPinViolation { .. }
        | ModelError::GradContractViolation { .. }
        | ModelError::ManifestValidationFailed(_)
        | ModelError::StateSlotMismatch(_)
        | ModelError::UnknownAdapter(_)
        | ModelError::MissingModalityCodec(_)
        | ModelError::MissingModalityBridge(_) => (SYNOP_ERR_INVALID_ARG, format!("{e}")),
        _ => (SYNOP_ERR_COMPUTE, format!("{e}")),
    }
}

#[inline]
fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
    match NonNull::new(ptr as *mut c_char) {
        None => Ok(None),
        Some(nn) => {
            // SAFETY: `nn` is non-null; caller guarantees a valid NUL-terminated C string for this call.
            let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
            cstr.to_str()
                .map(Some)
                .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
        }
    }
}

#[inline]
fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    if N == 0 {
        return buf;
    }
    let mut copy_len = s.len().min(N - 1);
    while copy_len > 0 && !s.is_char_boundary(copy_len) {
        copy_len -= 1;
    }
    buf[..copy_len].copy_from_slice(&s.as_bytes()[..copy_len]);
    buf[copy_len] = 0;
    buf
}

#[inline]
fn write_cstr_buf(
    s: &str,
    out_buf: *mut c_char,
    buf_cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    let bytes = s.as_bytes();
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = bytes.len();
        }
    }
    if out_buf.is_null() && buf_cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf as *mut u8, buf_cap, "out_buf")?;
    if buf_cap < bytes.len() + 1 {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf too small: need {}, got {buf_cap}", bytes.len() + 1),
        ));
    }
    dst[..bytes.len()].copy_from_slice(bytes);
    dst[bytes.len()] = 0;
    Ok(())
}

#[inline]
fn write_u32_buf(
    src: &[u32],
    out_buf: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> FfiResult<()> {
    if let Some(olen) = NonNull::new(out_len) {
        // SAFETY: `olen` is non-null and writable per C API contract.
        unsafe {
            *olen.as_ptr() = src.len();
        }
    }
    if out_buf.is_null() && cap == 0 {
        if out_len.is_null() {
            return Err((
                SYNOP_ERR_NULL_POINTER,
                "both out_buf and out_len are null".to_string(),
            ));
        }
        return Ok(());
    }
    let dst = require_slice_mut(out_buf, cap, "out_buf")?;
    if cap < src.len() {
        return Err((
            SYNOP_ERR_INVALID_ARG,
            format!("out_buf capacity {cap} < required {}", src.len()),
        ));
    }
    dst[..src.len()].copy_from_slice(src);
    Ok(())
}

fn parse_net_role(name: &str) -> FfiResult<NetRole> {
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
        other => Err((SYNOP_ERR_INVALID_ARG, format!("unknown NetRole '{other}'"))),
    }
}

fn parse_quant_preset(name: &str) -> FfiResult<QuantRecipePreset> {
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
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown QuantRecipePreset '{other}'"),
        )),
    }
}

fn parse_modality_kind(name: &str) -> FfiResult<ModalityKind> {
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
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown ModalityKind '{other}'"),
        )),
    }
}

fn parse_descale_granularity(name: &str) -> FfiResult<AttnDescaleGranularity> {
    match name.to_ascii_lowercase().as_str() {
        "none" => Ok(AttnDescaleGranularity::None),
        "per_tensor" => Ok(AttnDescaleGranularity::PerTensor),
        "per_layer" => Ok(AttnDescaleGranularity::PerLayer),
        "per_head" => Ok(AttnDescaleGranularity::PerHead),
        "per_token" => Ok(AttnDescaleGranularity::PerToken),
        "per_page" => Ok(AttnDescaleGranularity::PerPage),
        "per_head_and_page" => Ok(AttnDescaleGranularity::PerHeadAndPage),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown AttnDescaleGranularity '{other}'"),
        )),
    }
}

fn parse_scaling_type(name: &str) -> FfiResult<ScalingType> {
    match name.to_ascii_lowercase().as_str() {
        "none" => Ok(ScalingType::None),
        "per_tensor" => Ok(ScalingType::PerTensor),
        "per_channel" => Ok(ScalingType::PerChannel),
        "block1x128" => Ok(ScalingType::Block1x128),
        "ocp_microscaling32" | "mxfp" => Ok(ScalingType::OcpMicroscaling32),
        "nvfp4" | "nvfp4_two_level16" => Ok(ScalingType::Nvfp4TwoLevel16),
        "delayed_amax" => Ok(ScalingType::DelayedAmax),
        other => Err((
            SYNOP_ERR_INVALID_ARG,
            format!("unknown ScalingType '{other}'"),
        )),
    }
}

const QUANT_RECIPE_PRESET_NAMES: [&str; 14] = [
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
];

fn builtin_recipes() -> [&'static dyn ModelArchitectureRecipe; 31] {
    [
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
    ]
}

// ============================================================================
// Fixed-Layout C99 POD Structs
// ============================================================================

/// C99 POD snapshot of a parsed HuggingFace `config.json` (`112` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelHfConfigInfo {
    pub rope_theta: f64,
    pub rms_norm_eps: f64,
    pub vocab_size: u32,
    pub hidden_size: u32,
    pub intermediate_size: u32,
    pub num_hidden_layers: u32,
    pub num_attention_heads: u32,
    pub num_key_value_heads: u32,
    pub architectures_count: u32,
    pub _pad0: u32,
    pub model_type: [u8; 64],
}

/// C99 POD snapshot of `ModelCard` & `ModelConfig` capabilities (`208` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelCardInfo {
    pub parameter_count_total: u64,
    pub parameter_count_tied_unique: u64,
    pub topology_fingerprint: u64,
    pub capabilities_bits: u64,
    pub vocab_size: u32,
    pub max_context_len: u32,
    pub runtime_slot_count: u32,
    pub _pad0: u32,
    pub model_id: [u8; 96],
    pub arch_family: [u8; 64],
}

/// C99 POD topology summary for `BuiltArchitecture` and `ModelGraphBuilder` (`120` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelTopologyInfo {
    pub role_capabilities_bits: u64,
    pub subnet_count: u32,
    pub param_count: u32,
    pub edge_count: u32,
    pub port_binding_count: u32,
    pub model_id: [u8; 96],
}

/// C99 POD snapshot of `PrecisionScope` (`152` bytes, `align(1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelPrecisionScopeInfo {
    pub forward_dtype: [u8; 24],
    pub backward_dtype: [u8; 24],
    pub accum_dtype: [u8; 24],
    pub norm_accum_dtype: [u8; 24],
    pub softmax_accum_dtype: [u8; 24],
    pub residual_dtype: [u8; 24],
    pub allow_tf32: u8,
    pub allow_fp8_gemm: u8,
    pub _pad0: [u8; 6],
}

/// C99 POD resolved 4-domain precision entry for a parameter path (`104` bytes, `align(1)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelPrecisionPathInfo {
    pub weight_format: [u8; 48],
    pub forward_dtype: [u8; 24],
    pub accum_dtype: [u8; 24],
    pub fp32_coord_pinned: u8,
    pub _pad0: [u8; 7],
}

/// C99 POD snapshot of `QatStePolicy` (`8` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopModelQatStePolicyInfo {
    pub surrogate_kind: u32,
    pub mode: u8,
    pub is_dual_axis: u8,
    pub stochastic_bwd_rounding: u8,
    pub clamp_grad_outside_range: u8,
}

/// C99 POD snapshot of `KvCachePrecisionSpec` (`84` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelKvCachePrecisionInfo {
    pub k_dtype: [u8; 24],
    pub v_dtype: [u8; 24],
    pub scale_dtype: [u8; 24],
    pub quant_group_size: u32,
    pub descale_granularity: u8,
    pub k_scaling: u8,
    pub v_scaling: u8,
    pub allow_fp8_qk_gemm: u8,
    pub force_fp32_softmax_lse: u8,
    pub is_valid: u8,
    pub _pad0: [u8; 2],
}

/// C99 POD snapshot of `ModalitySpanHeader` (`112` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelModalitySpanHeaderInfo {
    pub mm_hash: [u8; 32],
    pub token_offset: u32,
    pub token_len: u32,
    pub custom_modality_id: u32,
    pub flags: u8,
    pub _pad0: [u8; 3],
    pub encoder_role: [u8; 32],
    pub kind: [u8; 32],
}

/// C99 POD snapshot of `EncoderProjectorBridge` (`144` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelEncoderProjectorBridgeInfo {
    pub output_dim: u32,
    pub custom_modality_id: u32,
    pub has_projector_role: u8,
    pub requires_fp32_coords: u8,
    pub _pad0: [u8; 6],
    pub kind: [u8; 32],
    pub encoder_role: [u8; 32],
    pub projector_role: [u8; 32],
    pub target_role: [u8; 32],
}

/// C99 POD inspection result for Safetensors/GGUF weight source bytes (`64` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct SynopModelWeightSourceInfo {
    pub total_bytes: u64,
    pub entry_count: u32,
    pub _pad0: u32,
    pub format_family: [u8; 48],
}

/// C99 POD snapshot of `ModelStateContainer` epoch & slot metadata (`24` bytes, `align(8)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopModelStateStampInfo {
    pub epoch: u64,
    pub generation: u64,
    pub slot_count: u32,
    pub _pad0: u32,
}

/// C99 POD catalog & compile-time witness anchoring all 138 `synop-model` `pub use` symbols
/// (`48` bytes, `align(4)`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct SynopModelArchitectureCatalog {
    pub exported_symbol_count: u32,
    pub builtin_recipe_count: u32,
    pub quant_recipe_preset_count: u32,
    pub weight_source_format_count: u32,
    pub gpt2_unicode_vocab_size: u32,
    pub model_config_bytes: u32,
    pub path_precision_entry_bytes: u32,
    pub state_epoch_stamp_bytes: u32,
    pub modality_hash_bytes: u32,
    pub modality_span_header_bytes: u32,
    pub weight_shard_entry_bytes: u32,
    pub _pad0: u32,
}

const _: () = {
    assert!(core::mem::size_of::<SynopModelHfConfigInfo>() == 112);
    assert!(!core::mem::needs_drop::<SynopModelHfConfigInfo>());
    assert!(core::mem::size_of::<SynopModelCardInfo>() == 208);
    assert!(!core::mem::needs_drop::<SynopModelCardInfo>());
    assert!(core::mem::size_of::<SynopModelTopologyInfo>() == 120);
    assert!(!core::mem::needs_drop::<SynopModelTopologyInfo>());
    assert!(core::mem::size_of::<SynopModelPrecisionScopeInfo>() == 152);
    assert!(!core::mem::needs_drop::<SynopModelPrecisionScopeInfo>());
    assert!(core::mem::size_of::<SynopModelPrecisionPathInfo>() == 104);
    assert!(!core::mem::needs_drop::<SynopModelPrecisionPathInfo>());
    assert!(core::mem::size_of::<SynopModelQatStePolicyInfo>() == 8);
    assert!(!core::mem::needs_drop::<SynopModelQatStePolicyInfo>());
    assert!(core::mem::size_of::<SynopModelKvCachePrecisionInfo>() == 84);
    assert!(!core::mem::needs_drop::<SynopModelKvCachePrecisionInfo>());
    assert!(core::mem::size_of::<SynopModelModalitySpanHeaderInfo>() == 112);
    assert!(!core::mem::needs_drop::<SynopModelModalitySpanHeaderInfo>());
    assert!(core::mem::size_of::<SynopModelEncoderProjectorBridgeInfo>() == 144);
    assert!(!core::mem::needs_drop::<SynopModelEncoderProjectorBridgeInfo>());
    assert!(core::mem::size_of::<SynopModelWeightSourceInfo>() == 64);
    assert!(!core::mem::needs_drop::<SynopModelWeightSourceInfo>());
    assert!(core::mem::size_of::<SynopModelStateStampInfo>() == 24);
    assert!(!core::mem::needs_drop::<SynopModelStateStampInfo>());
    assert!(core::mem::size_of::<SynopModelArchitectureCatalog>() == 48);
    assert!(!core::mem::needs_drop::<SynopModelArchitectureCatalog>());
};

// ============================================================================
// Opaque 8-Byte RAII Handles
// ============================================================================

pub struct SynopModelHfConfigHandle {
    inner: HfConfig,
}

pub struct SynopModelArchRegistryHandle {
    inner: ArchitectureRegistry,
}

pub struct SynopModelBuiltArchHandle {
    inner: BuiltArchitecture,
}

pub struct SynopModelWeightBankHandle {
    inner: Arc<WeightBank>,
}

pub struct SynopModelAdapterLayerWeightsHandle {
    inner: AdapterLayerWeights,
}

pub struct SynopModelAdapterBankHandle {
    inner: Arc<AdapterBank>,
}

pub struct SynopModelBoundRuntimeHandle {
    inner: Arc<BoundModelRuntime>,
}

pub struct SynopModelPrecisionManagerHandle {
    inner: PrecisionMapManager,
}

pub struct SynopModelStateContainerHandle {
    inner: StateBank,
}

pub struct SynopModelTokenizerHandle {
    inner: Arc<dyn TokenizerBackend>,
}

pub struct SynopModelTokenizerRegistryHandle {
    inner: TokenizerRegistry,
}

pub struct SynopModelActionSafetyBoundsHandle {
    inner: ActionSafetyBounds,
}

pub struct SynopModelPathGlobMatcherHandle {
    inner: PathGlobMatcher,
}

pub struct SynopModelParamTransformHandle {
    inner: ParamTransform,
}

pub struct SynopModelWeightKeyMapperHandle {
    inner: WeightKeyMapper,
}

pub struct SynopModelShardedManifestHandle {
    inner: ShardedWeightManifest,
}

pub struct SynopModelModalityPayloadHandle {
    inner: ModalityPayload,
}

pub struct SynopModelModalityCodecRegistryHandle {
    inner: ModalityCodecRegistry,
}

pub struct SynopModelGraphBuilderHandle {
    inner: Option<ModelGraphBuilder>,
}

// ============================================================================
// 1. HfConfig & ArchitectureRegistry & BuiltArchitecture
// ============================================================================

/// Parses a HuggingFace `config.json` string into a `SynopModelHfConfigHandle`.
#[no_mangle]
pub extern "C" fn synop_model_hf_config_from_json(
    json_cstr: *const c_char,
    out_handle: *mut *mut SynopModelHfConfigHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(json_cstr, "json_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = HfConfig::from_json_str(json).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelHfConfigHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelHfConfigHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_hf_config_free(handle: *mut SynopModelHfConfigHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_hf_config_from_json`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Reads fixed metadata fields from `SynopModelHfConfigHandle`.
#[no_mangle]
pub extern "C" fn synop_model_hf_config_info(
    handle: *const SynopModelHfConfigHandle,
    out_info: *mut SynopModelHfConfigInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let c = &h.inner;
        *out = SynopModelHfConfigInfo {
            rope_theta: f64::from(c.rope_theta),
            rms_norm_eps: f64::from(c.rms_norm_eps),
            vocab_size: c.vocab_size as u32,
            hidden_size: c.hidden_size as u32,
            intermediate_size: c.intermediate_size as u32,
            num_hidden_layers: c.num_hidden_layers as u32,
            num_attention_heads: c.num_attention_heads as u32,
            num_key_value_heads: c.num_key_value_heads as u32,
            architectures_count: c.architectures.len() as u32,
            _pad0: 0,
            model_type: copy_str_buf::<64>(&c.model_type),
        };
        Ok(())
    })
}

/// Writes the architecture class name at `index` from `HfConfig::architectures`.
#[no_mangle]
pub extern "C" fn synop_model_hf_config_architecture_at(
    handle: *const SynopModelHfConfigHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let arch = h.inner.architectures.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "architecture index {index} out of range (len={})",
                    h.inner.architectures.len()
                ),
            )
        })?;
        write_cstr_buf(arch, out_buf, cap, out_len)
    })
}

/// Creates an `ArchitectureRegistry` pre-loaded with all 31 built-in model families.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_with_builtins(
    out_handle: *mut *mut SynopModelArchRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = ArchitectureRegistry::with_builtin_recipes();
        *out_slot = Box::into_raw(Box::new(SynopModelArchRegistryHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelArchRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_free(handle: *mut SynopModelArchRegistryHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_arch_registry_with_builtins`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the number of registered architecture recipes.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_recipe_count(
    handle: *const SynopModelArchRegistryHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.recipe_count() as u32;
        Ok(())
    })
}

/// Checks whether `model_type_cstr` is supported by a recipe in the registry.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_supports_model_type(
    handle: *const SynopModelArchRegistryHandle,
    model_type_cstr: *const c_char,
    out_supported: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let model_type = require_cstr(model_type_cstr, "model_type_cstr")?;
        let out = require_non_null_mut(out_supported, "out_supported")?;
        let json = format!(r#"{{"model_type":"{model_type}"}}"#);
        *out = HfConfig::from_json_str(&json)
            .ok()
            .and_then(|cfg| h.inner.find_for(&cfg))
            .is_some();
        Ok(())
    })
}

/// Builds a `BuiltArchitecture` directly from a HuggingFace `config.json` string.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_build_from_json(
    handle: *const SynopModelArchRegistryHandle,
    config_json_cstr: *const c_char,
    seed: u64,
    out_built: *mut *mut SynopModelBuiltArchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let config_json = require_cstr(config_json_cstr, "config_json_cstr")?;
        let out_slot = require_non_null_mut(out_built, "out_built")?;
        let ctx = cpu_ctx()?;
        let built = h
            .inner
            .build_from_json(&ctx, config_json, seed)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelBuiltArchHandle { inner: built }));
        Ok(())
    })
}

/// Builds a `BuiltArchitecture` from a parsed `SynopModelHfConfigHandle`.
#[no_mangle]
pub extern "C" fn synop_model_arch_registry_build_from_config(
    handle: *const SynopModelArchRegistryHandle,
    cfg: *const SynopModelHfConfigHandle,
    seed: u64,
    out_built: *mut *mut SynopModelBuiltArchHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let c = require_non_null(cfg, "cfg")?;
        let out_slot = require_non_null_mut(out_built, "out_built")?;
        let ctx = cpu_ctx()?;
        let built = h
            .inner
            .build_from_config(&ctx, &c.inner, seed)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelBuiltArchHandle { inner: built }));
        Ok(())
    })
}

/// Frees a `SynopModelBuiltArchHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_built_arch_free(handle: *mut SynopModelBuiltArchHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_arch_registry_build_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the built architecture's recipe family name into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_family_name(
    handle: *const SynopModelBuiltArchHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.family_name, out_buf, cap, out_len)
    })
}

/// Writes the built architecture's HuggingFace `model_type` string into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_model_type(
    handle: *const SynopModelBuiltArchHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&h.inner.model_type, out_buf, cap, out_len)
    })
}

/// Populates `SynopModelCardInfo` from a built architecture's `ModelCard` and `ModelConfig`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_card(
    handle: *const SynopModelBuiltArchHandle,
    out_card: *mut SynopModelCardInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_card, "out_card")?;
        let c = h.inner.instance.card();
        let cfg = h.inner.instance.config();
        *out = SynopModelCardInfo {
            parameter_count_total: c.parameter_count_total,
            parameter_count_tied_unique: c.parameter_count_tied_unique,
            topology_fingerprint: c.topology_fingerprint,
            capabilities_bits: u64::from(cfg.capabilities.0),
            vocab_size: c.vocab_size,
            max_context_len: c.max_context_len,
            runtime_slot_count: c.runtime_slot_count,
            _pad0: 0,
            model_id: copy_str_buf::<96>(&c.model_id),
            arch_family: copy_str_buf::<64>(&format!("{:?}", c.arch_family)),
        };
        Ok(())
    })
}

/// Populates `SynopModelTopologyInfo` inspecting subnets, params, edges, and port bindings.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_topology(
    handle: *const SynopModelBuiltArchHandle,
    out_topology: *mut SynopModelTopologyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_topology, "out_topology")?;
        let reg = h.inner.instance.registry();
        let card = h.inner.instance.card();
        *out = SynopModelTopologyInfo {
            role_capabilities_bits: u64::from(card.capabilities.0),
            subnet_count: reg.subnets().len() as u32,
            param_count: reg.path_registry().params().len() as u32,
            edge_count: reg.edges().len() as u32,
            port_binding_count: reg.port_bindings().len() as u32,
            model_id: copy_str_buf::<96>(&card.model_id),
        };
        Ok(())
    })
}

/// Writes the local parameter path at `index` in `unified_paths()` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_param_path_at(
    handle: *const SynopModelBuiltArchHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let params = h.inner.instance.unified_paths().params();
        let p = params.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!("param index {index} out of range (len={})", params.len()),
            )
        })?;
        write_cstr_buf(&p.local_path, out_buf, cap, out_len)
    })
}

/// Writes the canonical parameter path at `index` in `registry().path_registry()` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_canonical_param_path_at(
    handle: *const SynopModelBuiltArchHandle,
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let params = h.inner.instance.registry().path_registry().params();
        let p = params.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "canonical param index {index} out of range (len={})",
                    params.len()
                ),
            )
        })?;
        write_cstr_buf(&p.canonical_path, out_buf, cap, out_len)
    })
}

/// Maps a HuggingFace checkpoint key to its SynOP canonical path using the built architecture's `WeightKeyMapper`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_map_hf_key(
    handle: *const SynopModelBuiltArchHandle,
    hf_key_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hf_key = require_cstr(hf_key_cstr, "hf_key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.key_mapper.map_hf_to_synop(hf_key) {
            Some(mapped) => {
                *found_ref = true;
                write_cstr_buf(&mapped, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Executes a forward pass through the built architecture's multi-subnet DAG via `ModelExecutor`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_forward(
    handle: *const SynopModelBuiltArchHandle,
    input_tensor: *const SynopTensorHandle,
    entry_role_cstr: *const c_char,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hx = require_non_null(input_tensor, "input_tensor")?;
        let role_name = optional_cstr(entry_role_cstr, "entry_role_cstr")?.unwrap_or("backbone");
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let role = parse_net_role(role_name)?;
        let mut init = BTreeMap::new();
        init.insert(
            role,
            TensorPacket::single(TensorPacket::PORT_INPUT, hx.as_dense().clone()),
        );
        let outs =
            ModelExecutor::forward_dag_ports_for_adapter(&h.inner.instance, &ctx, &init, None)
                .map_err(map_model_err)?;
        let pkt = outs
            .get(&NetRole::LM_HEAD)
            .or_else(|| outs.values().last())
            .ok_or_else(|| {
                (
                    SYNOP_ERR_COMPUTE,
                    "forward_dag produced no output packets".to_string(),
                )
            })?;
        let t = pkt
            .get(TensorPacket::PORT_OUTPUT)
            .or_else(|| pkt.iter().next().map(|(_, v)| v))
            .ok_or_else(|| {
                (
                    SYNOP_ERR_COMPUTE,
                    "output packet has no tensors".to_string(),
                )
            })?;
        *out_slot = SynopTensorHandle::into_raw(t.clone());
        Ok(())
    })
}

/// Creates a `PrecisionMapManager` over the built architecture using `preset_cstr` (NULL defaults to `"mixed_bf16"`).
#[no_mangle]
pub extern "C" fn synop_model_built_arch_precision_manager(
    handle: *const SynopModelBuiltArchHandle,
    preset_cstr: *const c_char,
    out_mgr: *mut *mut SynopModelPrecisionManagerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let preset_name = optional_cstr(preset_cstr, "preset_cstr")?.unwrap_or("mixed_bf16");
        let out_slot = require_non_null_mut(out_mgr, "out_mgr")?;
        let p = parse_quant_preset(preset_name)?;
        let reg = Arc::clone(h.inner.instance.registry());
        let mut defaults = BTreeMap::new();
        for sub in reg.subnets() {
            let entry = p
                .into_entry(sub.role, None, None, None)
                .map_err(map_model_err)?;
            defaults.insert(sub.role, entry);
        }
        let mgr = PrecisionMapManager::new(reg, defaults, Vec::new()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelPrecisionManagerHandle { inner: mgr }));
        Ok(())
    })
}

/// Allocates and binds a zero-initialized `WeightBank` covering all parameters of the built architecture.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_create_weight_bank(
    handle: *const SynopModelBuiltArchHandle,
    out_bank: *mut *mut SynopModelWeightBankHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_bank, "out_bank")?;
        let ctx = cpu_ctx()?;
        let reg: Arc<NetRegistry> = Arc::clone(h.inner.instance.registry());
        let mut pairs = Vec::new();
        for p in reg.path_registry().params() {
            let t = DenseTensor::zeros_f32(&ctx, &p.shape).map_err(map_compute_err)?;
            pairs.push((p.id, t));
        }
        let binder = WeightBufferBinder::new(reg);
        let bank = binder
            .bind_batch_tensors(&pairs, Vec::new(), 1)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelWeightBankHandle {
            inner: Arc::new(bank),
        }));
        Ok(())
    })
}

/// Creates a lock-free snapshot `AdapterBank` bound to the built architecture and its `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_create_adapter_bank(
    handle: *const SynopModelBuiltArchHandle,
    weight_bank: *const SynopModelWeightBankHandle,
    max_resident: u32,
    out_bank: *mut *mut SynopModelAdapterBankHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let wb = require_non_null(weight_bank, "weight_bank")?;
        let out_slot = require_non_null_mut(out_bank, "out_bank")?;
        let reg = Arc::clone(h.inner.instance.registry());
        let cap = if max_resident == 0 {
            64usize
        } else {
            max_resident as usize
        };
        let inner =
            AdapterBank::new(reg, Arc::clone(&wb.inner), None, cap).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelAdapterBankHandle {
            inner: Arc::new(inner),
        }));
        Ok(())
    })
}

/// Binds a `BuiltArchitecture` and `AdapterBank` into a `BoundModelRuntime`.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_create_bound_runtime(
    handle: *const SynopModelBuiltArchHandle,
    adapter_bank: *const SynopModelAdapterBankHandle,
    out_rt: *mut *mut SynopModelBoundRuntimeHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let ab = require_non_null(adapter_bank, "adapter_bank")?;
        let out_slot = require_non_null_mut(out_rt, "out_rt")?;
        let inst = Arc::new(h.inner.instance.clone());
        let rt = BoundModelRuntime::new(inst, Arc::clone(&ab.inner)).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelBoundRuntimeHandle {
            inner: Arc::new(rt),
        }));
        Ok(())
    })
}

/// Creates an empty CoW `ModelStateContainer` (`StateBank`) scoped to the built architecture's registry.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_state_container(
    handle: *const SynopModelBuiltArchHandle,
    out_state: *mut *mut SynopModelStateContainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_state, "out_state")?;
        let reg = Arc::clone(h.inner.instance.registry());
        let inner = ModelStateContainer::from_entries(reg, Vec::new()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelStateContainerHandle { inner }));
        Ok(())
    })
}

/// Inspects raw Safetensors or GGUF weight source bytes against the built architecture's registry.
#[no_mangle]
pub extern "C" fn synop_model_built_arch_inspect_weight_source(
    handle: *const SynopModelBuiltArchHandle,
    format_cstr: *const c_char,
    raw_bytes: *const u8,
    raw_len: usize,
    out_info: *mut SynopModelWeightSourceInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let format = require_cstr(format_cstr, "format_cstr")?;
        let raw = require_slice(raw_bytes, raw_len, "raw_bytes")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let ctx = cpu_ctx()?;
        let reg = h.inner.instance.registry();
        match format.to_ascii_lowercase().as_str() {
            "safetensors" => {
                let src = SafetensorsWeightSource::from_bytes(reg, "mem.safetensors", raw, &ctx)
                    .map_err(map_model_err)?;
                *out = SynopModelWeightSourceInfo {
                    total_bytes: src.manifest().total_bytes(),
                    entry_count: src.manifest().entries().len() as u32,
                    _pad0: 0,
                    format_family: copy_str_buf::<48>(src.manifest().format_family()),
                };
                Ok(())
            }
            "gguf" => {
                let src = GgufWeightSource::from_bytes(reg, "mem.gguf", raw)
                    .map_err(map_model_err)?;
                *out = SynopModelWeightSourceInfo {
                    total_bytes: src.manifest().total_bytes(),
                    entry_count: src.manifest().entries().len() as u32,
                    _pad0: 0,
                    format_family: copy_str_buf::<48>(src.manifest().format_family()),
                };
                Ok(())
            }
            other => Err((
                SYNOP_ERR_INVALID_ARG,
                format!("unknown weight source format '{other}' (expected safetensors/gguf)"),
            )),
        }
    })
}

// ============================================================================
// 2. WeightBank, AdapterLayerWeights, AdapterBank & BoundModelRuntime
// ============================================================================

/// Frees a `SynopModelWeightBankHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_free(handle: *mut SynopModelWeightBankHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_create_weight_bank`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the generation epoch of a `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_epoch(
    handle: *const SynopModelWeightBankHandle,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        *out = h.inner.epoch();
        Ok(())
    })
}

/// Queries total physical weight bytes held by a `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_total_physical_bytes(
    handle: *const SynopModelWeightBankHandle,
    out_bytes: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_bytes, "out_bytes")?;
        *out = h.inner.total_physical_bytes();
        Ok(())
    })
}

/// Verifies completeness and alias-group integrity of a `WeightBank`.
#[no_mangle]
pub extern "C" fn synop_model_weight_bank_verify_complete(
    handle: *const SynopModelWeightBankHandle,
    out_ok: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ok, "out_ok")?;
        h.inner.verify_complete().map_err(map_model_err)?;
        let slots: Vec<Option<DenseTensor>> = h
            .inner
            .registry()
            .path_registry()
            .params()
            .iter()
            .map(|p| h.inner.get(p.id).cloned())
            .collect();
        AliasGroupVerifier::verify_all_groups(h.inner.registry(), &slots)
            .map_err(map_model_err)?;
        *out = true;
        Ok(())
    })
}

/// Constructs LoRA `AdapterLayerWeights` for `path_index`.
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_lora(
    path_index: u32,
    lora_a: *const SynopTensorHandle,
    lora_b: *const SynopTensorHandle,
    rank: u16,
    alpha: f32,
    out_handle: *mut *mut SynopModelAdapterLayerWeightsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let la = require_non_null(lora_a, "lora_a")?.as_dense();
        let lb = require_non_null(lora_b, "lora_b")?.as_dense();
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !alpha.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, "LoRA alpha must be finite".to_string()));
        }
        if la.rank() < 2 || lb.rank() < 2 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "LoRA matrices lora_a and lora_b must have rank >= 2".to_string(),
            ));
        }
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid path_index".to_string()))?;
        let spec = AdapterWeightSpec::lora(
            pid,
            rank,
            la.dims()[1] as u32,
            lb.dims()[0] as u32,
            alpha,
            ScalarDType::F32,
        );
        let inner =
            AdapterLayerWeights::new_lora(spec, la.clone(), lb.clone()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelAdapterLayerWeightsHandle { inner }));
        Ok(())
    })
}

/// Constructs Steering-vector `AdapterLayerWeights` for `path_index`.
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_steering(
    path_index: u32,
    vector: *const SynopTensorHandle,
    alpha: f32,
    out_handle: *mut *mut SynopModelAdapterLayerWeightsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let vr = require_non_null(vector, "vector")?.as_dense();
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !alpha.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "steering alpha must be finite".to_string(),
            ));
        }
        if vr.rank() < 1 {
            return Err((
                SYNOP_ERR_INVALID_ARG,
                "steering vector must have rank >= 1".to_string(),
            ));
        }
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid path_index".to_string()))?;
        let spec =
            AdapterWeightSpec::steering(pid, vr.dims()[0] as u32, alpha, ScalarDType::F32);
        let inner =
            AdapterLayerWeights::new_steering(spec, vr.clone()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelAdapterLayerWeightsHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelAdapterLayerWeightsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_free(
    handle: *mut SynopModelAdapterLayerWeightsHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_adapter_layer_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Composes `AdapterLayerWeights` onto `base_weight` without mutating the base weight tensor.
#[no_mangle]
pub extern "C" fn synop_model_adapter_layer_apply(
    handle: *const SynopModelAdapterLayerWeightsHandle,
    base_weight: *const SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let bw = require_non_null(base_weight, "base_weight")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = h
            .inner
            .compose_onto_base(&ctx, bw.as_dense())
            .map_err(map_model_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Frees a `SynopModelAdapterBankHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_free(handle: *mut SynopModelAdapterBankHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_create_adapter_bank`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the number of resident adapters in the `AdapterBank` snapshot.
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_adapter_count(
    handle: *const SynopModelAdapterBankHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.load_snapshot().adapter_count() as u32;
        Ok(())
    })
}

/// Registers an adapter slot into the `AdapterBank` and writes the new epoch into `out_epoch`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_adapter_bank_register_adapter(
    handle: *const SynopModelAdapterBankHandle,
    adapter_id: u32,
    name_cstr: *const c_char,
    role_cstr: *const c_char,
    kind_cstr: *const c_char,
    layers: *const *const SynopModelAdapterLayerWeightsHandle,
    layer_count: usize,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let name = require_cstr(name_cstr, "name_cstr")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let kind_str = optional_cstr(kind_cstr, "kind_cstr")?.unwrap_or("lora");
        let layer_ptrs = require_slice(layers, layer_count, "layers")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "adapter_id must be > 0".to_string()))?;
        let ak = match kind_str.to_ascii_lowercase().as_str() {
            "lora" => AdapterKind::LoRa,
            "dora" => AdapterKind::DoRa,
            "steering" => AdapterKind::Steering,
            other => {
                return Err((
                    SYNOP_ERR_INVALID_ARG,
                    format!("unknown AdapterKind '{other}' (expected lora/dora/steering)"),
                ))
            }
        };
        let mut lvec = Vec::with_capacity(layer_count);
        for (i, &lp) in layer_ptrs.iter().enumerate() {
            let lh = require_non_null(lp, &format!("layers[{i}]"))?;
            lvec.push(lh.inner.clone());
        }
        let slot = AdapterSlot::new(aid, name.to_string(), ak, role, lvec).map_err(map_model_err)?;
        *out = h.inner.register_adapter(slot).map_err(map_model_err)?;
        Ok(())
    })
}

/// Atomically swaps the active adapter (`has_adapter_id == false` clears active adapter).
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_swap_active_adapter(
    handle: *const SynopModelAdapterBankHandle,
    has_adapter_id: bool,
    adapter_id: u32,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        let aid = if has_adapter_id {
            Some(
                AdapterId::new(adapter_id)
                    .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "adapter_id must be > 0".to_string()))?,
            )
        } else {
            None
        };
        let _scoped: ScopedAdapterOverlay =
            h.inner.scoped_overlay(aid).map_err(map_model_err)?;
        *out = h.inner.swap_active_adapter(aid).map_err(map_model_err)?;
        Ok(())
    })
}

/// Unloads an adapter from the `AdapterBank` and writes the new epoch into `out_epoch`.
#[no_mangle]
pub extern "C" fn synop_model_adapter_bank_unload_adapter(
    handle: *const SynopModelAdapterBankHandle,
    adapter_id: u32,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "adapter_id must be > 0".to_string()))?;
        *out = h.inner.unload_adapter(aid).map_err(map_model_err)?;
        Ok(())
    })
}

/// Frees a `SynopModelBoundRuntimeHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_bound_runtime_free(handle: *mut SynopModelBoundRuntimeHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_create_bound_runtime`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the bound runtime's `model_id` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_bound_runtime_model_id(
    handle: *const SynopModelBoundRuntimeHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&h.inner.instance().card().model_id, out_buf, cap, out_len)
    })
}

/// Queries the resident adapter count exposed by a `BoundModelRuntime`.
#[no_mangle]
pub extern "C" fn synop_model_bound_runtime_adapter_count(
    handle: *const SynopModelBoundRuntimeHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.adapter_bank().load_snapshot().adapter_count() as u32;
        Ok(())
    })
}

// ============================================================================
// 3. Precision SSOT (PrecisionMapManager, PrecisionScope, QatStePolicy, KvCachePrecisionSpec)
// ============================================================================

/// Frees a `SynopModelPrecisionManagerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_precision_manager_free(
    handle: *mut SynopModelPrecisionManagerHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_precision_manager`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the monotonic guard epoch of a `PrecisionMapManager`.
#[no_mangle]
pub extern "C" fn synop_model_precision_manager_guard_epoch(
    handle: *const SynopModelPrecisionManagerHandle,
    out_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_epoch, "out_epoch")?;
        *out = h.inner.guard_epoch();
        Ok(())
    })
}

/// Resolves the 4-domain precision entry for `path_index` and optional `role_cstr` (NULL = `"backbone"`).
#[no_mangle]
pub extern "C" fn synop_model_precision_manager_resolve_path(
    handle: *const SynopModelPrecisionManagerHandle,
    path_index: u32,
    role_cstr: *const c_char,
    out_info: *mut SynopModelPrecisionPathInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let role_name = optional_cstr(role_cstr, "role_cstr")?.unwrap_or("backbone");
        let out = require_non_null_mut(out_info, "out_info")?;
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "invalid path_index".to_string()))?;
        let role = parse_net_role(role_name)?;
        let e = h.inner.resolve_4domain(role, pid).map_err(map_model_err)?;
        *out = SynopModelPrecisionPathInfo {
            weight_format: copy_str_buf::<48>(&format!("{:?}", e.weight_format)),
            forward_dtype: copy_str_buf::<24>(e.activation_scope.forward_dtype.canonical_name()),
            accum_dtype: copy_str_buf::<24>(e.activation_scope.accum_dtype.canonical_name()),
            fp32_coord_pinned: u8::from(e.fp32_coord_pinned),
            _pad0: [0u8; 7],
        };
        Ok(())
    })
}

/// Builds a `PrecisionScope` from Layer 0 dtype policy for `forward_dtype_cstr`.
#[no_mangle]
pub extern "C" fn synop_model_precision_scope_from_dtype(
    forward_dtype_cstr: *const c_char,
    out_info: *mut SynopModelPrecisionScopeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let dt_name = require_cstr(forward_dtype_cstr, "forward_dtype_cstr")?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let dt = parse_dtype(dt_name)?;
        let sc = PrecisionScope::from_layer0_policy(dt);
        *out = SynopModelPrecisionScopeInfo {
            forward_dtype: copy_str_buf::<24>(sc.forward_dtype.canonical_name()),
            backward_dtype: copy_str_buf::<24>(sc.backward_dtype.canonical_name()),
            accum_dtype: copy_str_buf::<24>(sc.accum_dtype.canonical_name()),
            norm_accum_dtype: copy_str_buf::<24>(sc.norm_accum_dtype.canonical_name()),
            softmax_accum_dtype: copy_str_buf::<24>(sc.softmax_accum_dtype.canonical_name()),
            residual_dtype: copy_str_buf::<24>(sc.residual_dtype.canonical_name()),
            allow_tf32: u8::from(sc.allow_tf32),
            allow_fp8_gemm: u8::from(sc.allow_fp8_gemm),
            _pad0: [0u8; 6],
        };
        Ok(())
    })
}

/// Queries the number of built-in `QuantRecipePreset` variants (14).
#[no_mangle]
pub extern "C" fn synop_model_quant_recipe_preset_count(out_count: *mut usize) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = QUANT_RECIPE_PRESET_NAMES.len();
        Ok(())
    })
}

/// Writes the canonical `QuantRecipePreset` name at `index` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_quant_recipe_preset_at(
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let name = QUANT_RECIPE_PRESET_NAMES.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "quant preset index {index} out of range (len={})",
                    QUANT_RECIPE_PRESET_NAMES.len()
                ),
            )
        })?;
        write_cstr_buf(name, out_buf, cap, out_len)
    })
}

/// Constructs a `QatStePolicy` and writes its POD snapshot into `out_info`.
#[no_mangle]
pub extern "C" fn synop_model_qat_ste_policy_init(
    dual_axis: bool,
    stochastic_bwd_rounding: bool,
    clamp_grad_outside_range: bool,
    out_info: *mut SynopModelQatStePolicyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_info, "out_info")?;
        let policy = QatStePolicy {
            surrogate: SurrogateKind::StraightThrough,
            mode: if dual_axis {
                QatStePolicy::MODE_DUAL_AXIS_STE
            } else {
                QatStePolicy::MODE_WEIGHT_ONLY_STE
            },
            stochastic_bwd_rounding,
            clamp_grad_outside_range,
            _pad: 0,
        };
        *out = SynopModelQatStePolicyInfo {
            surrogate_kind: policy.surrogate as u32,
            mode: policy.mode,
            is_dual_axis: u8::from(policy.mode == QatStePolicy::MODE_DUAL_AXIS_STE),
            stochastic_bwd_rounding: u8::from(policy.stochastic_bwd_rounding),
            clamp_grad_outside_range: u8::from(policy.clamp_grad_outside_range),
        };
        Ok(())
    })
}

/// Constructs and validates a `KvCachePrecisionSpec` and populates `out_info`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_kv_cache_precision_spec_validate(
    k_dtype_cstr: *const c_char,
    v_dtype_cstr: *const c_char,
    scale_dtype_cstr: *const c_char,
    descale_granularity_cstr: *const c_char,
    k_scaling_cstr: *const c_char,
    v_scaling_cstr: *const c_char,
    allow_fp8_qk_gemm: bool,
    force_fp32_softmax_lse: bool,
    quant_group_size: u16,
    out_info: *mut SynopModelKvCachePrecisionInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let k_dt = parse_dtype(require_cstr(k_dtype_cstr, "k_dtype_cstr")?)?;
        let v_dt = parse_dtype(require_cstr(v_dtype_cstr, "v_dtype_cstr")?)?;
        let s_dt = match optional_cstr(scale_dtype_cstr, "scale_dtype_cstr")? {
            Some(s) => parse_dtype(s)?,
            None => ScalarDType::F32,
        };
        let dg = parse_descale_granularity(
            optional_cstr(descale_granularity_cstr, "descale_granularity_cstr")?
                .unwrap_or("per_head"),
        )?;
        let ks = parse_scaling_type(
            optional_cstr(k_scaling_cstr, "k_scaling_cstr")?.unwrap_or("per_channel"),
        )?;
        let vs = parse_scaling_type(
            optional_cstr(v_scaling_cstr, "v_scaling_cstr")?.unwrap_or("per_channel"),
        )?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let spec = KvCachePrecisionSpec {
            k_dtype: k_dt,
            v_dtype: v_dt,
            scale_dtype: s_dt,
            descale_granularity: dg,
            k_scaling: ks,
            v_scaling: vs,
            allow_fp8_qk_gemm,
            force_fp32_softmax_lse,
            quant_group_size: if quant_group_size == 0 {
                128
            } else {
                quant_group_size
            },
            _pad: [0; 2],
        };
        spec.validate().map_err(map_model_err)?;
        *out = SynopModelKvCachePrecisionInfo {
            k_dtype: copy_str_buf::<24>(&format!("{:?}", spec.k_dtype)),
            v_dtype: copy_str_buf::<24>(&format!("{:?}", spec.v_dtype)),
            scale_dtype: copy_str_buf::<24>(&format!("{:?}", spec.scale_dtype)),
            quant_group_size: u32::from(spec.quant_group_size),
            descale_granularity: spec.descale_granularity as u8,
            k_scaling: spec.k_scaling as u8,
            v_scaling: spec.v_scaling as u8,
            allow_fp8_qk_gemm: u8::from(spec.allow_fp8_qk_gemm),
            force_fp32_softmax_lse: u8::from(spec.force_fp32_softmax_lse),
            is_valid: 1,
            _pad0: [0u8; 2],
        };
        Ok(())
    })
}

// ============================================================================
// 4. CoW ModelStateContainer (`StateBank`)
// ============================================================================

/// Frees a `SynopModelStateContainerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_state_container_free(handle: *mut SynopModelStateContainerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_built_arch_state_container` or `fork_branch`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Reads epoch, generation, and slot count from a `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_stamp(
    handle: *const SynopModelStateContainerHandle,
    out_stamp: *mut SynopModelStateStampInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_stamp, "out_stamp")?;
        let stamp = h.inner.stamp();
        *out = SynopModelStateStampInfo {
            epoch: stamp.epoch,
            generation: stamp.generation,
            slot_count: h.inner.len() as u32,
            _pad0: 0,
        };
        Ok(())
    })
}

/// Advances the state container epoch with CAS check against `expected_epoch`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_advance_epoch(
    handle: *mut SynopModelStateContainerHandle,
    expected_epoch: u64,
    out_next_epoch: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_next_epoch, "out_next_epoch")?;
        *out = h
            .inner
            .advance_epoch(expected_epoch)
            .map_err(map_model_err)?;
        Ok(())
    })
}

/// Inserts a `SpikingStateSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_spiking(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    membrane_potential: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let mp = require_non_null(membrane_potential, "membrane_potential")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let slot = SpikingStateSlot::new(mp.as_dense().clone(), None).map_err(map_model_err)?;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::Spiking),
                ModelStateSlot::Spiking(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `WorldLatentSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_world_latent(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    latent_z: *const SynopTensorHandle,
    world_step: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let lz = require_non_null(latent_z, "latent_z")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let slot = WorldLatentSlot::new(lz.as_dense().clone(), None, None, world_step);
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::WorldLatent),
                ModelStateSlot::WorldLatent(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `ControlWindowSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_control_window(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    obs_window: *const SynopTensorHandle,
    action_chunk: *const SynopTensorHandle,
    control_hz: u32,
    tick: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let obs = require_non_null(obs_window, "obs_window")?;
        let act = require_non_null(action_chunk, "action_chunk")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let hz = if control_hz == 0 { 50 } else { control_hz };
        let slot = ControlWindowSlot::new(
            obs.as_dense().clone(),
            act.as_dense().clone(),
            None,
            hz,
            tick,
        )
        .map_err(map_model_err)?;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::ControlWindow),
                ModelStateSlot::ControlWindow(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `DenoisingTrajectorySlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_denoising_trajectory(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    noisy_latent: *const SynopTensorHandle,
    total_steps: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let nl = require_non_null(noisy_latent, "noisy_latent")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let steps = if total_steps == 0 { 10 } else { total_steps };
        let slot =
            DenoisingTrajectorySlot::new(nl.as_dense().clone(), steps).map_err(map_model_err)?;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::DenoisingTrajectory),
                ModelStateSlot::DenoisingTrajectory(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `DiscreteDiffusionStateSlot` into the `ModelStateContainer` and writes remaining masks.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_state_container_insert_discrete_diffusion(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    prompt_tokens: *const u32,
    prompt_len: usize,
    gen_len: usize,
    mask_token_id: u32,
    total_steps: u32,
    out_remaining_masks: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let prompt = require_slice(prompt_tokens, prompt_len, "prompt_tokens")?;
        let out_rem = require_non_null_mut(out_remaining_masks, "out_remaining_masks")?;
        let ctx = cpu_ctx()?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let g_len = if gen_len == 0 { 8 } else { gen_len };
        let steps = if total_steps == 0 { 4 } else { total_steps };
        let slot = DiscreteDiffusionStateSlot::new(
            prompt,
            g_len,
            mask_token_id,
            steps,
            ctx.device().handle(),
        )
        .map_err(map_model_err)?;
        *out_rem = slot.remaining_masks() as u32;
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::DiscreteDiffusion),
                ModelStateSlot::DiscreteDiffusion(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Inserts a `CalibrationStatsSlot` into the `ModelStateContainer`.
#[no_mangle]
pub extern "C" fn synop_model_state_container_insert_calibration_stats(
    handle: *mut SynopModelStateContainerHandle,
    role_cstr: *const c_char,
    slot_id: u32,
    amax_tensor: *const SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let amax = require_non_null(amax_tensor, "amax_tensor")?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "slot_id must be > 0".to_string()))?;
        let slot = CalibrationStatsSlot::from_fp8_amax(amax.as_dense().clone());
        h.inner
            .insert_slot(
                StateSlotKey::new(role, sid, ModelStateSlotKind::CalibrationAndStats),
                ModelStateSlot::CalibrationAndStats(slot),
            )
            .map(|_| ())
            .map_err(map_model_err)
    })
}

/// Forks a `ModelStateContainer` with O(1) CoW (`deep == false`) or deep detach (`deep == true`).
#[no_mangle]
pub extern "C" fn synop_model_state_container_fork_branch(
    handle: *const SynopModelStateContainerHandle,
    deep: bool,
    out_forked: *mut *mut SynopModelStateContainerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out_slot = require_non_null_mut(out_forked, "out_forked")?;
        let ctx = cpu_ctx()?;
        let policy = if deep {
            StateForkPolicy::DeepDetachSequence
        } else {
            StateForkPolicy::ZeroCopyCowAll
        };
        let forked = h
            .inner
            .fork_branch(policy, if deep { Some(&ctx) } else { None })
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelStateContainerHandle { inner: forked }));
        Ok(())
    })
}

// ============================================================================
// 5. Pure-Rust Multilingual Tokenizers
// ============================================================================

/// Loads any supported HuggingFace `tokenizer.json` into a `SynopModelTokenizerHandle`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_from_hf_json(
    json_cstr: *const c_char,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(json_cstr, "json_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = TokenizerLoader::from_hf_tokenizer_json(json).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ByteLevelBpeTokenizer` and wraps it as a `SynopModelTokenizerHandle`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_tokenizer_byte_level_bpe_new(
    vocab_tokens: *const *const c_char,
    vocab_ids: *const u32,
    vocab_len: usize,
    merge_lefts: *const *const c_char,
    merge_rights: *const *const c_char,
    merge_len: usize,
    special_ids: *const u32,
    special_len: usize,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let tok_ptrs = require_slice(vocab_tokens, vocab_len, "vocab_tokens")?;
        let id_slice = require_slice(vocab_ids, vocab_len, "vocab_ids")?;
        let mut vocab = HashMap::with_capacity(vocab_len);
        for (i, (&tp, &id)) in tok_ptrs.iter().zip(id_slice.iter()).enumerate() {
            let t = require_cstr(tp, &format!("vocab_tokens[{i}]"))?;
            vocab.insert(t.to_string(), id);
        }
        let mut merges = Vec::with_capacity(merge_len);
        if merge_len > 0 {
            let lefts = require_slice(merge_lefts, merge_len, "merge_lefts")?;
            let rights = require_slice(merge_rights, merge_len, "merge_rights")?;
            for (i, (&lp, &rp)) in lefts.iter().zip(rights.iter()).enumerate() {
                let l = require_cstr(lp, &format!("merge_lefts[{i}]"))?;
                let r = require_cstr(rp, &format!("merge_rights[{i}]"))?;
                merges.push((l.to_string(), r.to_string()));
            }
        }
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let tok = ByteLevelBpeTokenizer::new(vocab, &merges, specials, SpecialTokenIds::default())
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle {
            inner: Arc::new(tok),
        }));
        Ok(())
    })
}

/// Constructs a `WordPieceTokenizer` and wraps it as a `SynopModelTokenizerHandle`.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_tokenizer_wordpiece_new(
    vocab_tokens: *const *const c_char,
    vocab_ids: *const u32,
    vocab_len: usize,
    continuing_prefix_cstr: *const c_char,
    special_ids: *const u32,
    special_len: usize,
    lowercase: bool,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let tok_ptrs = require_slice(vocab_tokens, vocab_len, "vocab_tokens")?;
        let id_slice = require_slice(vocab_ids, vocab_len, "vocab_ids")?;
        let mut vocab = HashMap::with_capacity(vocab_len);
        for (i, (&tp, &id)) in tok_ptrs.iter().zip(id_slice.iter()).enumerate() {
            let t = require_cstr(tp, &format!("vocab_tokens[{i}]"))?;
            vocab.insert(t.to_string(), id);
        }
        let prefix =
            optional_cstr(continuing_prefix_cstr, "continuing_prefix_cstr")?.unwrap_or("##");
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let tok = WordPieceTokenizer::new(
            vocab,
            prefix,
            specials,
            SpecialTokenIds::default(),
            lowercase,
        )
        .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle {
            inner: Arc::new(tok),
        }));
        Ok(())
    })
}

/// Constructs a SentencePiece Viterbi `UnigramTokenizer` and wraps it as a `SynopModelTokenizerHandle`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_unigram_new(
    pieces: *const *const c_char,
    scores: *const f64,
    piece_len: usize,
    special_ids: *const u32,
    special_len: usize,
    add_dummy_prefix: bool,
    out_handle: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let piece_ptrs = require_slice(pieces, piece_len, "pieces")?;
        let score_slice = require_slice(scores, piece_len, "scores")?;
        let mut pairs = Vec::with_capacity(piece_len);
        for (i, (&pp, &sc)) in piece_ptrs.iter().zip(score_slice.iter()).enumerate() {
            if !sc.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    format!("non-finite unigram score at index {i}"),
                ));
            }
            let p = require_cstr(pp, &format!("pieces[{i}]"))?;
            pairs.push((p.to_string(), sc));
        }
        let specials = require_slice(special_ids, special_len, "special_ids")?;
        let tok =
            UnigramTokenizer::new(pairs, specials, SpecialTokenIds::default(), add_dummy_prefix)
                .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle {
            inner: Arc::new(tok),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelTokenizerHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_free(handle: *mut SynopModelTokenizerHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_tokenizer_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the tokenizer algorithm name (e.g. `"ByteLevelBPE"`, `"WordPiece"`, `"Unigram"`) into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_algorithm_name(
    handle: *const SynopModelTokenizerHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.algorithm_name(), out_buf, cap, out_len)
    })
}

/// Queries the vocabulary size of a `SynopModelTokenizerHandle`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_vocab_size(
    handle: *const SynopModelTokenizerHandle,
    out_size: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_size, "out_size")?;
        *out = h.inner.vocab_size() as u32;
        Ok(())
    })
}

/// Resolves a token string to its integer ID (`*out_found = false` if missing).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_token_to_id(
    handle: *const SynopModelTokenizerHandle,
    token_cstr: *const c_char,
    out_id: *mut u32,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let tok = require_cstr(token_cstr, "token_cstr")?;
        let id_ref = require_non_null_mut(out_id, "out_id")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.token_to_id(tok) {
            Some(id) => {
                *id_ref = id;
                *found_ref = true;
            }
            None => {
                *id_ref = 0;
                *found_ref = false;
            }
        }
        Ok(())
    })
}

/// Resolves a token integer ID to its UTF-8 string (`*out_found = false` if missing).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_id_to_token(
    handle: *const SynopModelTokenizerHandle,
    id: u32,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.id_to_token(id) {
            Some(s) => {
                *found_ref = true;
                write_cstr_buf(s, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Queries whether `id` is registered as a special token.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_is_special_token(
    handle: *const SynopModelTokenizerHandle,
    id: u32,
    out_is_special: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_is_special, "out_is_special")?;
        *out = h.inner.is_special_token(id);
        Ok(())
    })
}

/// Encodes `text_cstr` into token IDs (`out_ids == NULL && cap == 0` queries required length).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_encode(
    handle: *const SynopModelTokenizerHandle,
    text_cstr: *const c_char,
    add_special_tokens: bool,
    out_ids: *mut u32,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let text = require_cstr(text_cstr, "text_cstr")?;
        let ids = h
            .inner
            .encode(text, add_special_tokens)
            .map_err(map_model_err)?;
        write_u32_buf(&ids, out_ids, cap, out_len)
    })
}

/// Decodes token IDs into a UTF-8 string (`out_buf == NULL && cap == 0` queries required byte length).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_decode(
    handle: *const SynopModelTokenizerHandle,
    ids: *const u32,
    ids_len: usize,
    skip_special_tokens: bool,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let id_slice = require_slice(ids, ids_len, "ids")?;
        let text = h
            .inner
            .decode(id_slice, skip_special_tokens)
            .map_err(map_model_err)?;
        write_cstr_buf(&text, out_buf, cap, out_len)
    })
}

/// Creates a new `TokenizerRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_registry_new(
    out_handle: *mut *mut SynopModelTokenizerRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerRegistryHandle {
            inner: TokenizerRegistry::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelTokenizerRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_registry_free(
    handle: *mut SynopModelTokenizerRegistryHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_tokenizer_registry_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Loads a HuggingFace `tokenizer.json` string through `TokenizerRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_tokenizer_registry_load_hf_json(
    handle: *const SynopModelTokenizerRegistryHandle,
    json_cstr: *const c_char,
    out_tokenizer: *mut *mut SynopModelTokenizerHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let json = require_cstr(json_cstr, "json_cstr")?;
        let out_slot = require_non_null_mut(out_tokenizer, "out_tokenizer")?;
        let inner = h
            .inner
            .load_hf_tokenizer_json(json)
            .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelTokenizerHandle { inner }));
        Ok(())
    })
}

/// Writes the reversible GPT-2 byte-to-Unicode character for `byte_val` (`0..=255`) as UTF-8.
#[no_mangle]
pub extern "C" fn synop_model_gpt2_byte_to_unicode_at(
    byte_val: u8,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let (b2u, _) = rust_gpt2_byte_to_unicode();
        let ch = b2u[usize::from(byte_val)];
        let mut tmp = [0u8; 4];
        let s = ch.encode_utf8(&mut tmp);
        write_cstr_buf(s, out_buf, cap, out_len)
    })
}

// ============================================================================
// 6. Multimodal Routing, BLAKE2b-256, Safety Bounds & Bridges
// ============================================================================

/// Returns whether a `ModalityKind` requires GATE-07 FP32 spatial coordinates.
#[no_mangle]
pub extern "C" fn synop_model_modality_requires_fp32_coords(
    kind_cstr: *const c_char,
    out_required: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let kind = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let out = require_non_null_mut(out_required, "out_required")?;
        *out = kind.requires_fp32_coords();
        Ok(())
    })
}

/// Computes the 32-byte RFC 7693 BLAKE2b-256 `ModalityHash` for a payload buffer.
#[no_mangle]
#[allow(clippy::too_many_arguments)]
pub extern "C" fn synop_model_modality_hash(
    kind_cstr: *const c_char,
    codec_id: u32,
    shape: *const i64,
    rank: usize,
    dtype_cstr: *const c_char,
    raw_bytes: *const u8,
    raw_len: usize,
    out_digest_32: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let shape_s = require_slice(shape, rank, "shape")?;
        let dt = parse_dtype(require_cstr(dtype_cstr, "dtype_cstr")?)?;
        let raw = require_slice(raw_bytes, raw_len, "raw_bytes")?;
        let dst = require_slice_mut(out_digest_32, 32, "out_digest_32")?;
        let h = ModalityHash::from_payload_bytes(
            mk,
            codec_id,
            shape_s,
            StorageFormat::Dense(dt),
            raw,
        );
        dst.copy_from_slice(&h.digest);
        Ok(())
    })
}

/// Computes a 32-byte RFC 7693 BLAKE2b-256 digest with optional 16-byte personalization.
#[no_mangle]
pub extern "C" fn synop_model_blake2b_256(
    data: *const u8,
    len: usize,
    personalization_16: *const u8,
    out_digest_32: *mut u8,
) -> SynopStatus {
    ffi_guard(|| {
        let slice = require_slice(data, len, "data")?;
        let dst = require_slice_mut(out_digest_32, 32, "out_digest_32")?;
        let mut h = if personalization_16.is_null() {
            Blake2b256::new()
        } else {
            let p = require_slice(personalization_16, 16, "personalization_16")?;
            let mut arr = [0u8; 16];
            arr.copy_from_slice(p);
            Blake2b256::with_personalization(Some(&arr))
        };
        h.update(slice);
        dst.copy_from_slice(&h.finalize());
        Ok(())
    })
}

/// Constructs `ActionSafetyBounds` for Physical AI / VLA action clamping.
#[no_mangle]
pub extern "C" fn synop_model_action_safety_bounds_new(
    lower: *const f32,
    upper: *const f32,
    len: usize,
    has_max_abs_delta: bool,
    max_abs_delta: f32,
    out_handle: *mut *mut SynopModelActionSafetyBoundsHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let lo = require_slice(lower, len, "lower")?;
        let hi = require_slice(upper, len, "upper")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let delta = if has_max_abs_delta {
            if !max_abs_delta.is_finite() {
                return Err((
                    SYNOP_ERR_NON_FINITE,
                    "max_abs_delta must be finite".to_string(),
                ));
            }
            Some(max_abs_delta)
        } else {
            None
        };
        let inner =
            ActionSafetyBounds::new(lo.to_vec(), hi.to_vec(), delta).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelActionSafetyBoundsHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelActionSafetyBoundsHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_action_safety_bounds_free(
    handle: *mut SynopModelActionSafetyBoundsHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_action_safety_bounds_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Clamps an action chunk tensor against `ActionSafetyBounds` and optional previous action vector.
#[no_mangle]
pub extern "C" fn synop_model_action_safety_bounds_clamp(
    handle: *const SynopModelActionSafetyBoundsHandle,
    chunk: *const SynopTensorHandle,
    prev_action: *const f32,
    prev_action_len: usize,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hc = require_non_null(chunk, "chunk")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let pa = if prev_action.is_null() && prev_action_len == 0 {
            None
        } else {
            Some(require_slice(prev_action, prev_action_len, "prev_action")?)
        };
        let out = h
            .inner
            .clamp_action_chunk(&ctx, hc.as_dense(), pa)
            .map_err(map_model_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Constructs a `ModalityPayload` for `kind_cstr` and `primary` tensor.
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_new(
    kind_cstr: *const c_char,
    primary: *const SynopTensorHandle,
    out_handle: *mut *mut SynopModelModalityPayloadHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let hp = require_non_null(primary, "primary")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = ModalityPayload::new(mk, hp.as_dense().clone()).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelModalityPayloadHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelModalityPayloadHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_free(handle: *mut SynopModelModalityPayloadHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_modality_payload_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Validates a `ModalityPayload` (including GATE-07 FP32 coordinate enforcement).
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_validate(
    handle: *const SynopModelModalityPayloadHandle,
    out_ok: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_ok, "out_ok")?;
        h.inner.validate().map_err(map_model_err)?;
        *out = true;
        Ok(())
    })
}

/// Writes the debug name of a `ModalityPayload`'s `ModalityKind` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_modality_payload_kind(
    handle: *const SynopModelModalityPayloadHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(&format!("{:?}", h.inner.kind), out_buf, cap, out_len)
    })
}

/// Creates a new empty `ModalityCodecRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_new(
    out_handle: *mut *mut SynopModelModalityCodecRegistryHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopModelModalityCodecRegistryHandle {
            inner: ModalityCodecRegistry::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelModalityCodecRegistryHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_free(
    handle: *mut SynopModelModalityCodecRegistryHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_modality_codec_registry_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Registers a `DenseF32ModalityCodec` input codec in `ModalityCodecRegistry`.
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_register_dense_f32_input(
    handle: *const SynopModelModalityCodecRegistryHandle,
    id: u32,
    kind_cstr: *const c_char,
    feature_dim: u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let codec: Arc<dyn ModalityInputCodec> =
            Arc::new(DenseF32ModalityCodec::new(id, mk, feature_dim as usize));
        h.inner.register_input(codec).map_err(map_model_err)
    })
}

/// Checks whether an input codec is registered for `kind_cstr`.
#[no_mangle]
pub extern "C" fn synop_model_modality_codec_registry_has_input_codec(
    handle: *const SynopModelModalityCodecRegistryHandle,
    kind_cstr: *const c_char,
    out_has: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let mk = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let out = require_non_null_mut(out_has, "out_has")?;
        *out = h.inner.input_codec(mk).is_ok();
        Ok(())
    })
}

/// Constructs a `ModalitySpanHeader` and populates `SynopModelModalitySpanHeaderInfo`.
#[no_mangle]
pub extern "C" fn synop_model_modality_span_header_init(
    token_offset: u32,
    token_len: u32,
    encoder_role_cstr: *const c_char,
    kind_cstr: *const c_char,
    flags: u8,
    out_info: *mut SynopModelModalitySpanHeaderInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let role = parse_net_role(
            optional_cstr(encoder_role_cstr, "encoder_role_cstr")?.unwrap_or("vision_encoder"),
        )?;
        let kind = parse_modality_kind(optional_cstr(kind_cstr, "kind_cstr")?.unwrap_or("vision"))?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let hdr = ModalitySpanHeader {
            mm_hash: ModalityHash::NONE,
            token_offset,
            token_len,
            encoder_role: role,
            kind,
            flags,
            custom_modality_id: 0,
            _pad: [0; 2],
        };
        *out = SynopModelModalitySpanHeaderInfo {
            mm_hash: hdr.mm_hash.digest,
            token_offset: hdr.token_offset,
            token_len: hdr.token_len,
            custom_modality_id: u32::from(hdr.custom_modality_id),
            flags: hdr.flags,
            _pad0: [0u8; 3],
            encoder_role: copy_str_buf::<32>(&hdr.encoder_role.to_string()),
            kind: copy_str_buf::<32>(&format!("{:?}", hdr.kind)),
        };
        Ok(())
    })
}

/// Constructs an `EncoderProjectorBridge` and populates `SynopModelEncoderProjectorBridgeInfo`.
#[no_mangle]
pub extern "C" fn synop_model_encoder_projector_bridge_init(
    kind_cstr: *const c_char,
    encoder_role_cstr: *const c_char,
    target_role_cstr: *const c_char,
    output_dim: u32,
    projector_role_cstr: *const c_char,
    requires_fp32_coords: bool,
    out_info: *mut SynopModelEncoderProjectorBridgeInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let kind = parse_modality_kind(require_cstr(kind_cstr, "kind_cstr")?)?;
        let encoder_role = parse_net_role(require_cstr(encoder_role_cstr, "encoder_role_cstr")?)?;
        let target_role = parse_net_role(require_cstr(target_role_cstr, "target_role_cstr")?)?;
        let projector_role = optional_cstr(projector_role_cstr, "projector_role_cstr")?
            .map(parse_net_role)
            .transpose()?;
        let out = require_non_null_mut(out_info, "out_info")?;
        let bridge = EncoderProjectorBridge {
            kind,
            custom_modality_id: 0,
            encoder_role,
            projector_role,
            target_role,
            output_dim,
            requires_state_slot: None,
            requires_fp32_coords,
        };
        let proj_str = bridge
            .projector_role
            .map(|r| r.to_string())
            .unwrap_or_default();
        *out = SynopModelEncoderProjectorBridgeInfo {
            output_dim: bridge.output_dim,
            custom_modality_id: u32::from(bridge.custom_modality_id),
            has_projector_role: u8::from(bridge.projector_role.is_some()),
            requires_fp32_coords: u8::from(bridge.requires_fp32_coords),
            _pad0: [0u8; 6],
            kind: copy_str_buf::<32>(&format!("{:?}", bridge.kind)),
            encoder_role: copy_str_buf::<32>(&bridge.encoder_role.to_string()),
            projector_role: copy_str_buf::<32>(&proj_str),
            target_role: copy_str_buf::<32>(&bridge.target_role.to_string()),
        };
        Ok(())
    })
}

// ============================================================================
// 7. PathGlobMatcher, ParamTransform, WeightKeyMapper, ShardedWeightManifest & ModelGraphBuilder
// ============================================================================

/// Compiles a `PathGlobMatcher` pattern.
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_new(
    pattern_cstr: *const c_char,
    out_handle: *mut *mut SynopModelPathGlobMatcherHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let pattern = require_cstr(pattern_cstr, "pattern_cstr")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = PathGlobMatcher::compile(pattern).map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelPathGlobMatcherHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelPathGlobMatcherHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_free(handle: *mut SynopModelPathGlobMatcherHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_path_glob_matcher_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Writes the compiled glob pattern into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_pattern(
    handle: *const SynopModelPathGlobMatcherHandle,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        write_cstr_buf(h.inner.pattern(), out_buf, cap, out_len)
    })
}

/// Tests whether `path_cstr` matches the compiled glob pattern.
#[no_mangle]
pub extern "C" fn synop_model_path_glob_matcher_matches(
    handle: *const SynopModelPathGlobMatcherHandle,
    path_cstr: *const c_char,
    out_matches: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let path = require_cstr(path_cstr, "path_cstr")?;
        let out = require_non_null_mut(out_matches, "out_matches")?;
        *out = h.inner.matches(path);
        Ok(())
    })
}

/// Constructs a `ParamTransform::WeightNorm`.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_weight_norm(
    magnitude_g: *const SynopTensorHandle,
    dim: i8,
    eps: f32,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let mg = require_non_null(magnitude_g, "magnitude_g")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() {
            return Err((SYNOP_ERR_NON_FINITE, "weight_norm eps must be finite".to_string()));
        }
        let inner = ParamTransform::WeightNorm {
            dim,
            eps,
            magnitude_g: mg.as_dense().clone(),
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ParamTransform::SpectralNorm`.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_spectral_norm(
    u_vec: *const SynopTensorHandle,
    power_iterations: u8,
    eps: f32,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let uv = require_non_null(u_vec, "u_vec")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        if !eps.is_finite() {
            return Err((
                SYNOP_ERR_NON_FINITE,
                "spectral_norm eps must be finite".to_string(),
            ));
        }
        let inner = ParamTransform::SpectralNorm {
            power_iterations: if power_iterations == 0 {
                1
            } else {
                power_iterations
            },
            eps,
            u_vec: uv.as_dense().clone(),
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ParamTransform::SemiStructured2To4`.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_semi_structured_2to4(
    mask_2_4: *const SynopTensorHandle,
    inner_axis: u8,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let m = require_non_null(mask_2_4, "mask_2_4")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let inner = ParamTransform::SemiStructured2To4 {
            mask_2_4: m.as_dense().clone(),
            inner_axis,
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Constructs a `ParamTransform::ScaleShift` (`shift` may be NULL).
#[no_mangle]
pub extern "C" fn synop_model_param_transform_scale_shift(
    scale: *const SynopTensorHandle,
    shift: *const SynopTensorHandle,
    axis: i8,
    out_handle: *mut *mut SynopModelParamTransformHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let sc = require_non_null(scale, "scale")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let sh = if shift.is_null() {
            None
        } else {
            Some(require_non_null(shift, "shift")?.as_dense().clone())
        };
        let inner = ParamTransform::ScaleShift {
            scale: sc.as_dense().clone(),
            shift: sh,
            axis,
        };
        *out_slot = Box::into_raw(Box::new(SynopModelParamTransformHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelParamTransformHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_param_transform_free(handle: *mut SynopModelParamTransformHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_param_transform_*`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Applies `ParamTransform` to `weight` and returns the transformed tensor.
#[no_mangle]
pub extern "C" fn synop_model_param_transform_apply(
    handle: *const SynopModelParamTransformHandle,
    weight: *const SynopTensorHandle,
    out_tensor: *mut *mut SynopTensorHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let hw = require_non_null(weight, "weight")?;
        let out_slot = require_non_null_mut(out_tensor, "out_tensor")?;
        let ctx = cpu_ctx()?;
        let out = h.inner.apply(&ctx, hw.as_dense()).map_err(map_model_err)?;
        *out_slot = SynopTensorHandle::into_raw(out);
        Ok(())
    })
}

/// Creates an empty `WeightKeyMapper`.
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_new(
    out_handle: *mut *mut SynopModelWeightKeyMapperHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        *out_slot = Box::into_raw(Box::new(SynopModelWeightKeyMapperHandle {
            inner: WeightKeyMapper::new(),
        }));
        Ok(())
    })
}

/// Frees a `SynopModelWeightKeyMapperHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_free(
    handle: *mut SynopModelWeightKeyMapperHandle,
) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_weight_key_mapper_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Adds an exact key mapping rule (`hf_key -> synop_key`).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_add_exact(
    handle: *mut SynopModelWeightKeyMapperHandle,
    hf_key_cstr: *const c_char,
    synop_key_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hf = require_cstr(hf_key_cstr, "hf_key_cstr")?;
        let sy = require_cstr(synop_key_cstr, "synop_key_cstr")?;
        h.inner.add_exact(hf.to_string(), sy.to_string());
        Ok(())
    })
}

/// Adds a prefix key mapping rule (`hf_prefix -> synop_prefix`).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_add_prefix(
    handle: *mut SynopModelWeightKeyMapperHandle,
    hf_prefix_cstr: *const c_char,
    synop_prefix_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let hf = require_cstr(hf_prefix_cstr, "hf_prefix_cstr")?;
        let sy = require_cstr(synop_prefix_cstr, "synop_prefix_cstr")?;
        h.inner.add_prefix(hf.to_string(), sy.to_string());
        Ok(())
    })
}

/// Queries the number of registered `WeightKeyRule` entries in a `WeightKeyMapper`.
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_rule_count(
    handle: *const SynopModelWeightKeyMapperHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        let rules: &[WeightKeyRule] = h.inner.rules();
        *out = rules.len() as u32;
        Ok(())
    })
}

/// Maps a HuggingFace key to a SynOP key (`*out_found = false` if no rule matches).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_map_hf_to_synop(
    handle: *const SynopModelWeightKeyMapperHandle,
    hf_key_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(hf_key_cstr, "hf_key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.map_hf_to_synop(key) {
            Some(mapped) => {
                *found_ref = true;
                write_cstr_buf(&mapped, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Maps a SynOP key back to a HuggingFace key (`*out_found = false` if no rule matches).
#[no_mangle]
pub extern "C" fn synop_model_weight_key_mapper_map_synop_to_hf(
    handle: *const SynopModelWeightKeyMapperHandle,
    synop_key_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
    out_found: *mut bool,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let key = require_cstr(synop_key_cstr, "synop_key_cstr")?;
        let found_ref = require_non_null_mut(out_found, "out_found")?;
        match h.inner.map_synop_to_hf(key) {
            Some(mapped) => {
                *found_ref = true;
                write_cstr_buf(&mapped, out_buf, cap, out_len)
            }
            None => {
                *found_ref = false;
                if let Some(olen) = NonNull::new(out_len) {
                    // SAFETY: `olen` is non-null and writable per C API contract.
                    unsafe {
                        *olen.as_ptr() = 0;
                    }
                }
                if !out_buf.is_null() && cap > 0 {
                    // SAFETY: `out_buf` is non-null with `cap > 0`.
                    unsafe {
                        *out_buf = 0;
                    }
                }
                Ok(())
            }
        }
    })
}

/// Constructs a ZIP-Slip guarded `ShardedWeightManifest` (`shard_digests_32` has `shard_count * 32` bytes).
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_new(
    format_family_cstr: *const c_char,
    shard_paths: *const *const c_char,
    shard_byte_sizes: *const u64,
    shard_digests_32: *const u8,
    shard_count: usize,
    out_handle: *mut *mut SynopModelShardedManifestHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let fmt = require_cstr(format_family_cstr, "format_family_cstr")?;
        let path_ptrs = require_slice(shard_paths, shard_count, "shard_paths")?;
        let sizes = require_slice(shard_byte_sizes, shard_count, "shard_byte_sizes")?;
        let digest_bytes_len = shard_count
            .checked_mul(32)
            .ok_or_else(|| (SYNOP_ERR_INVALID_ARG, "shard_count overflow".to_string()))?;
        let digest_bytes =
            require_slice(shard_digests_32, digest_bytes_len, "shard_digests_32")?;
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let mut owned_paths = Vec::with_capacity(shard_count);
        for (i, &pp) in path_ptrs.iter().enumerate() {
            owned_paths.push(require_cstr(pp, &format!("shard_paths[{i}]"))?);
        }
        let mut digests = Vec::with_capacity(shard_count);
        for chunk in digest_bytes.chunks_exact(32) {
            let mut arr = [0u8; 32];
            arr.copy_from_slice(chunk);
            digests.push(arr);
        }
        let inner = ShardedWeightManifest::new(
            fmt.to_string(),
            &owned_paths,
            sizes.to_vec(),
            digests,
            Vec::new(),
        )
        .map_err(map_model_err)?;
        *out_slot = Box::into_raw(Box::new(SynopModelShardedManifestHandle { inner }));
        Ok(())
    })
}

/// Frees a `SynopModelShardedManifestHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_free(handle: *mut SynopModelShardedManifestHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_sharded_manifest_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Queries the shard count of a `ShardedWeightManifest`.
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_shard_count(
    handle: *const SynopModelShardedManifestHandle,
    out_count: *mut u32,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = h.inner.shard_rel_paths().len() as u32;
        Ok(())
    })
}

/// Queries the deterministic 64-bit fingerprint of a `ShardedWeightManifest`.
#[no_mangle]
pub extern "C" fn synop_model_sharded_manifest_fingerprint(
    handle: *const SynopModelShardedManifestHandle,
    out_fingerprint: *mut u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null(handle, "handle")?;
        let out = require_non_null_mut(out_fingerprint, "out_fingerprint")?;
        *out = h.inner.manifest_fingerprint();
        Ok(())
    })
}

/// Creates a custom multi-subnet `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_new(
    model_id_cstr: *const c_char,
    hidden_size: u32,
    out_handle: *mut *mut SynopModelGraphBuilderHandle,
) -> SynopStatus {
    ffi_guard(|| {
        let model_id = optional_cstr(model_id_cstr, "model_id_cstr")?.unwrap_or("custom_dag");
        let out_slot = require_non_null_mut(out_handle, "out_handle")?;
        let dev = cpu_ctx()?.device().handle();
        let hs = if hidden_size == 0 { 16 } else { hidden_size };
        let cfg = ModelConfig::simple_decoder(32, hs, 1, 2);
        let card = ModelCard::new(
            model_id.to_string(),
            "v1",
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities(0),
        );
        let b = ModelGraphBuilder::new(cfg, dev)
            .map_err(map_model_err)?
            .with_card(card);
        *out_slot = Box::into_raw(Box::new(SynopModelGraphBuilderHandle { inner: Some(b) }));
        Ok(())
    })
}

/// Frees a `SynopModelGraphBuilderHandle` (NULL-safe no-op).
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_free(handle: *mut SynopModelGraphBuilderHandle) {
    if let Some(nn) = NonNull::new(handle) {
        // SAFETY: `nn` was allocated via `Box::into_raw` in `synop_model_graph_builder_new`.
        unsafe {
            drop(Box::from_raw(nn.as_ptr()));
        }
    }
}

/// Appends a `Linear` unary subnet to `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_add_linear_subnet(
    handle: *mut SynopModelGraphBuilderHandle,
    role_cstr: *const c_char,
    in_features: u32,
    out_features: u32,
    seed: u64,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let role = parse_net_role(require_cstr(role_cstr, "role_cstr")?)?;
        let ctx = cpu_ctx()?;
        let mut rng = synop_nn::SplitMix64::new(seed);
        let lin = Arc::new(
            synop_nn::Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(map_compute_err)?,
        );
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        match b.add_unary_subnet(role, lin) {
            Ok(next) => {
                h.inner = Some(next);
                Ok(())
            }
            Err(e) => Err(map_model_err(e)),
        }
    })
}

/// Connects two named ports between subnets in `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_connect_ports(
    handle: *mut SynopModelGraphBuilderHandle,
    src_role_cstr: *const c_char,
    src_port_cstr: *const c_char,
    dst_role_cstr: *const c_char,
    dst_port_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let src_role = parse_net_role(require_cstr(src_role_cstr, "src_role_cstr")?)?;
        let src_port = require_cstr(src_port_cstr, "src_port_cstr")?;
        let dst_role = parse_net_role(require_cstr(dst_role_cstr, "dst_role_cstr")?)?;
        let dst_port = require_cstr(dst_port_cstr, "dst_port_cstr")?;
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        let next = b
            .connect_ports(
                src_role,
                src_port.to_string(),
                dst_role,
                dst_port.to_string(),
            )
            .map_err(map_model_err)?;
        h.inner = Some(next);
        Ok(())
    })
}

/// Pins a canonical parameter path to GATE-07 FP32 coordinates in `ModelGraphBuilder`.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_pin_fp32_coord_path(
    handle: *mut SynopModelGraphBuilderHandle,
    canonical_path_cstr: *const c_char,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let path = require_cstr(canonical_path_cstr, "canonical_path_cstr")?;
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        h.inner = Some(b.pin_fp32_coord_path(path.to_string()));
        Ok(())
    })
}

/// Finalizes `ModelGraphBuilder` into a frozen `ModelInstance` and writes its topology summary.
#[no_mangle]
pub extern "C" fn synop_model_graph_builder_build_summary(
    handle: *mut SynopModelGraphBuilderHandle,
    out_topology: *mut SynopModelTopologyInfo,
) -> SynopStatus {
    ffi_guard(|| {
        let h = require_non_null_mut(handle, "handle")?;
        let out = require_non_null_mut(out_topology, "out_topology")?;
        let b = h.inner.take().ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                "ModelGraphBuilder already built".to_string(),
            )
        })?;
        let inst: ModelResult<ModelInstance> = b.build();
        let inst = inst.map_err(map_model_err)?;
        let reg: &NetRegistry = inst.registry();
        let path_reg: &PathRegistry = reg.path_registry();
        let subnets: &[SubnetDescriptor] = reg.subnets();
        let params: &[ParamDescriptor] = path_reg.params();
        let edges: &[TopologyEdge] = reg.edges();
        let bindings: &[PortEdgeBinding] = reg.port_bindings();
        let caps: ModelRoleCapabilities = inst.card().capabilities;
        *out = SynopModelTopologyInfo {
            role_capabilities_bits: u64::from(caps.0),
            subnet_count: subnets.len() as u32,
            param_count: params.len() as u32,
            edge_count: edges.len() as u32,
            port_binding_count: bindings.len() as u32,
            model_id: copy_str_buf::<96>(&inst.card().model_id),
        };
        Ok(())
    })
}

// ============================================================================
// 8. JSON Parser, Builtin Recipe Specs & Full 138-Symbol Architecture Catalog
// ============================================================================

/// Parses a JSON string using SynOP's zero-crate RFC 8259 parser and writes its value kind
/// (`"null"`, `"bool"`, `"number"`, `"string"`, `"array"`, `"object"`) into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_parse_json_kind(
    json_cstr: *const c_char,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let json = require_cstr(json_cstr, "json_cstr")?;
        let v = JsonValue::parse(json).map_err(map_model_err)?;
        let kind = match v {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "bool",
            JsonValue::Number(_) => "number",
            JsonValue::String(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) => "object",
        };
        write_cstr_buf(kind, out_buf, cap, out_len)
    })
}

/// Queries the number of built-in `ModelArchitectureRecipe` families (31).
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_count(out_count: *mut usize) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_count, "out_count")?;
        *out = builtin_recipes().len();
        Ok(())
    })
}

/// Writes the `family_name()` of built-in recipe `index` into `out_buf`.
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_family_at(
    index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let recipes = builtin_recipes();
        let r = recipes.get(index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "builtin recipe index {index} out of range (len={})",
                    recipes.len()
                ),
            )
        })?;
        write_cstr_buf(r.family_name(), out_buf, cap, out_len)
    })
}

/// Queries how many HuggingFace `model_type` strings built-in recipe `recipe_index` supports.
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_model_type_count(
    recipe_index: usize,
    out_count: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_count, "out_count")?;
        let recipes = builtin_recipes();
        let r = recipes.get(recipe_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "builtin recipe index {recipe_index} out of range (len={})",
                    recipes.len()
                ),
            )
        })?;
        *out = r.supported_model_types().len();
        Ok(())
    })
}

/// Writes the `type_index`-th supported `model_type` string of built-in recipe `recipe_index`.
#[no_mangle]
pub extern "C" fn synop_model_builtin_recipe_model_type_at(
    recipe_index: usize,
    type_index: usize,
    out_buf: *mut c_char,
    cap: usize,
    out_len: *mut usize,
) -> SynopStatus {
    ffi_guard(|| {
        let recipes = builtin_recipes();
        let r = recipes.get(recipe_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "builtin recipe index {recipe_index} out of range (len={})",
                    recipes.len()
                ),
            )
        })?;
        let types = r.supported_model_types();
        let mt = types.get(type_index).ok_or_else(|| {
            (
                SYNOP_ERR_INVALID_ARG,
                format!(
                    "model_type index {type_index} out of range for recipe '{0}' (len={1})",
                    r.family_name(),
                    types.len()
                ),
            )
        })?;
        write_cstr_buf(mt, out_buf, cap, out_len)
    })
}

/// Populates `SynopModelArchitectureCatalog` with live Layer 4 metadata and a compile-time
/// type/function witness anchoring all 138 `synop-model` `pub use` symbols.
#[no_mangle]
#[allow(clippy::type_complexity)]
pub extern "C" fn synop_model_architecture_catalog(
    out_catalog: *mut SynopModelArchitectureCatalog,
) -> SynopStatus {
    ffi_guard(|| {
        let out = require_non_null_mut(out_catalog, "out_catalog")?;
        let _fn_witness = (rust_gpt2_byte_to_unicode,);
        let _type_witness: Option<(
            (
                AdapterBank,
                AdapterId,
                AdapterKind,
                AdapterLayerWeights,
                AdapterOverlayBinding,
                AdapterSlot,
                AdapterSlotId,
                AdapterWeightSpec,
                ParamTransform,
                Box<dyn ParamTransformOp>,
                ScopedAdapterOverlay,
            ),
            (
                Blake2b256,
                JsonValue,
                ActionSafetyBounds,
                DenseF32ModalityCodec,
                EncodedModalityBatch,
                EncoderProjectorBridge,
                ModalityCodecRegistry,
                ModalityHash,
            ),
            (
                ModalityId,
                Box<dyn ModalityInputCodec>,
                ModalityKind,
                Box<dyn ModalityOutputCodec>,
                ModalityPayload,
                ModalityRouter,
                ModalitySpanHeader,
            ),
            (
                AttnDescaleGranularity,
                KvCachePrecisionSpec,
                PathPrecisionEntry,
                PrecisionMapManager,
                PrecisionRule,
                PrecisionScope,
                PrecisionUpdateReceipt,
                QatStePolicy,
                QuantFeedbackReport,
                QuantRecipePreset,
                ScalingType,
                SurrogateKind,
            ),
            (
                AelifNeuromorphicRecipe,
                ArchitectureRegistry,
                BuiltArchitecture,
                CausalGqaDecoderRecipe,
                ConformerAudioRecipe,
                ConvNeXtVisionRecipe,
                DeepSeekMlaRecipe,
                DeepSeekV4Recipe,
                DiffusionFlowDiTRecipe,
                DiffusionGemmaRecipe,
                Fno2dPdeRecipe,
                FrontierCompositeLayer,
                FrontierCompositeStack,
            ),
            (
                GaussianSplatting3dRecipe,
                GraphTransformerGpsRecipe,
                HNetRecipe,
                HfConfig,
                HybridSsmRecipe,
                InstantNgpNerfRecipe,
                KimiK3Recipe,
                LLaDARecipe,
                LinearAttentionHybridRecipe,
                LoopedTransformerRecipe,
                MiniMaxM4Msa2Recipe,
                Box<dyn ModelArchitectureRecipe>,
                MultilingualEncDecRecipe,
            ),
            (
                MultilingualEncoderRecipe,
                MultimodalVlmRecipe,
                NemotronLatentMoeRecipe,
                PhysicalVlaRecipe,
                Qwen4FrontierRecipe,
                RaonHelmertMhcRecipe,
                RnntConformerAsrRecipe,
                SpikformerRecipe,
                TiDARRecipe,
                TttTitansRecipe,
                WeightKeyMapper,
                WeightKeyRule,
                WorldModelRecipe,
            ),
            (
                BoundModelRuntime,
                Box<dyn ModelExecutor>,
                CalibrationStatsSlot,
                ControlWindowSlot,
                DenoisingTrajectorySlot,
                DiscreteDiffusionStateSlot,
                KvCacheStateRef,
                ModelStateContainer,
                ModelStateSlot,
                ModelStateSlotKind,
                Box<dyn RuntimeStatePayload>,
            ),
            (
                SpikingStateSlot,
                SsmRecurrentState,
                StateBank,
                StateBranchId,
                StateEpochStamp,
                StateForkPolicy,
                StateSlotId,
                StateSlotKey,
                WorldLatentSlot,
            ),
            (
                ByteLevelBpeTokenizer,
                SpecialTokenIds,
                Box<dyn TokenizerBackend>,
                TokenizerLoader,
                TokenizerRegistry,
                UnigramTokenizer,
                WordPieceTokenizer,
            ),
            (
                AliasGroupId,
                ModelArchFamily,
                ModelCard,
                ModelConfig,
                ModelError,
                ModelGraphBuilder,
                ModelInstance,
                ModelResult<()>,
                ModelRoleCapabilities,
                ModelRuntime,
            ),
            (
                NetRegistry,
                NetRole,
                ParamDescriptor,
                ParamPathId,
                PathGlobMatcher,
                PathRegistry,
                PortEdgeBinding,
                SubnetDescriptor,
                TopologyEdge,
            ),
            (
                AliasGroupVerifier,
                BoundWeightView<'static>,
                GgufWeightSource,
                Box<dyn ParamOverlayResolver>,
                QuantizedMemoryWeightSource,
                SafetensorsWeightSource,
                ShardedWeightManifest,
            ),
            (
                WeightBank,
                WeightBufferBinder,
                WeightBufferView,
                WeightShardEntry,
                Box<dyn WeightSource>,
                Box<dyn WeightSourceLoader>,
                WeightSourceRegistry,
            ),
        )> = None;

        let reg = ArchitectureRegistry::with_builtin_recipes();
        let ws_reg = WeightSourceRegistry::with_builtins();
        let (b2u, _) = rust_gpt2_byte_to_unicode();

        *out = SynopModelArchitectureCatalog {
            exported_symbol_count: 138,
            builtin_recipe_count: reg.recipe_count() as u32,
            quant_recipe_preset_count: QUANT_RECIPE_PRESET_NAMES.len() as u32,
            weight_source_format_count: ws_reg.registered_formats().len() as u32,
            gpt2_unicode_vocab_size: b2u.len() as u32,
            model_config_bytes: core::mem::size_of::<ModelConfig>() as u32,
            path_precision_entry_bytes: core::mem::size_of::<PathPrecisionEntry>() as u32,
            state_epoch_stamp_bytes: core::mem::size_of::<StateEpochStamp>() as u32,
            modality_hash_bytes: core::mem::size_of::<ModalityHash>() as u32,
            modality_span_header_bytes: core::mem::size_of::<ModalitySpanHeader>() as u32,
            weight_shard_entry_bytes: core::mem::size_of::<WeightShardEntry>() as u32,
            _pad0: 0,
        };
        Ok(())
    })
}
