use core::ffi::{
    CStr, c_char,
};
use core::ptr::NonNull;
use std::sync::Arc;

use synop_model::{
    ActionSafetyBounds, AdapterBank, AdapterLayerWeights, AelifNeuromorphicRecipe,
    ArchitectureRegistry, AttnDescaleGranularity, BoundModelRuntime, BuiltArchitecture,
    CausalGqaDecoderRecipe, ConformerAudioRecipe, ConvNeXtVisionRecipe, DeepSeekMlaRecipe,
    DeepSeekV4Recipe, DiffusionFlowDiTRecipe, DiffusionGemmaRecipe, Fno2dPdeRecipe,
    GaussianSplatting3dRecipe, GraphTransformerGpsRecipe, HNetRecipe, HfConfig, HybridSsmRecipe,
    InstantNgpNerfRecipe, KimiK3Recipe, LLaDARecipe, LinearAttentionHybridRecipe,
    LoopedTransformerRecipe, MiniMaxM4Msa2Recipe, ModalityCodecRegistry, ModalityKind,
    ModalityPayload, ModelArchitectureRecipe, ModelError, ModelGraphBuilder,
    MultilingualEncDecRecipe, MultilingualEncoderRecipe, MultimodalVlmRecipe,
    NemotronLatentMoeRecipe, NetRole, ParamTransform, PathGlobMatcher, PhysicalVlaRecipe,
    PrecisionMapManager, QuantRecipePreset, Qwen4FrontierRecipe, RaonHelmertMhcRecipe,
    RnntConformerAsrRecipe, ScalingType, ShardedWeightManifest, SpikformerRecipe, StateBank,
    TiDARRecipe, TokenizerBackend, TokenizerRegistry, TttTitansRecipe, WeightBank, WeightKeyMapper,
    WorldModelRecipe,
};

use crate::firewall::{
    FfiResult, SYNOP_ERR_COMPUTE, SYNOP_ERR_INVALID_ARG, SYNOP_ERR_NULL_POINTER, SynopStatus,
    require_slice_mut,
};

// ============================================================================
// Internal Helpers
// ============================================================================

#[inline]
pub(super) fn map_model_err(e: ModelError) -> (SynopStatus, String) {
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
pub(super) fn require_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<&'a str> {
    let nn = NonNull::new(ptr as *mut c_char)
        .ok_or_else(|| (SYNOP_ERR_NULL_POINTER, format!("null C string pointer: {name}")))?;
    // SAFETY: `nn` was verified non-null above; caller guarantees a valid NUL-terminated C string
    // living for the duration of this FFI call.
    let cstr = unsafe { CStr::from_ptr(nn.as_ptr()) };
    cstr.to_str()
        .map_err(|e| (SYNOP_ERR_INVALID_ARG, format!("invalid UTF-8 in {name}: {e}")))
}

#[inline]
pub(super) fn optional_cstr<'a>(ptr: *const c_char, name: &str) -> FfiResult<Option<&'a str>> {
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
pub(super) fn copy_str_buf<const N: usize>(s: &str) -> [u8; N] {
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
pub(super) fn write_cstr_buf(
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
pub(super) fn write_u32_buf(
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

pub(super) fn parse_net_role(name: &str) -> FfiResult<NetRole> {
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

pub(super) fn parse_quant_preset(name: &str) -> FfiResult<QuantRecipePreset> {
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

pub(super) fn parse_modality_kind(name: &str) -> FfiResult<ModalityKind> {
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

pub(super) fn parse_descale_granularity(name: &str) -> FfiResult<AttnDescaleGranularity> {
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

pub(super) fn parse_scaling_type(name: &str) -> FfiResult<ScalingType> {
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

pub(super) const QUANT_RECIPE_PRESET_NAMES: [&str; 14] = [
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

pub(super) fn builtin_recipes() -> [&'static dyn ModelArchitectureRecipe; 31] {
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
    pub(super) inner: HfConfig,
}

pub struct SynopModelArchRegistryHandle {
    pub(super) inner: ArchitectureRegistry,
}

pub struct SynopModelBuiltArchHandle {
    pub(super) inner: BuiltArchitecture,
}

pub struct SynopModelWeightBankHandle {
    pub(super) inner: Arc<WeightBank>,
}

pub struct SynopModelAdapterLayerWeightsHandle {
    pub(super) inner: AdapterLayerWeights,
}

pub struct SynopModelAdapterBankHandle {
    pub(super) inner: Arc<AdapterBank>,
}

pub struct SynopModelBoundRuntimeHandle {
    pub(super) inner: Arc<BoundModelRuntime>,
}

pub struct SynopModelPrecisionManagerHandle {
    pub(super) inner: PrecisionMapManager,
}

pub struct SynopModelStateContainerHandle {
    pub(super) inner: StateBank,
}

pub struct SynopModelTokenizerHandle {
    pub(super) inner: Arc<dyn TokenizerBackend>,
}

pub struct SynopModelTokenizerRegistryHandle {
    pub(super) inner: TokenizerRegistry,
}

pub struct SynopModelActionSafetyBoundsHandle {
    pub(super) inner: ActionSafetyBounds,
}

pub struct SynopModelPathGlobMatcherHandle {
    pub(super) inner: PathGlobMatcher,
}

pub struct SynopModelParamTransformHandle {
    pub(super) inner: ParamTransform,
}

pub struct SynopModelWeightKeyMapperHandle {
    pub(super) inner: WeightKeyMapper,
}

pub struct SynopModelShardedManifestHandle {
    pub(super) inner: ShardedWeightManifest,
}

pub struct SynopModelModalityPayloadHandle {
    pub(super) inner: ModalityPayload,
}

pub struct SynopModelModalityCodecRegistryHandle {
    pub(super) inner: ModalityCodecRegistry,
}

pub struct SynopModelGraphBuilderHandle {
    pub(super) inner: Option<ModelGraphBuilder>,
}
