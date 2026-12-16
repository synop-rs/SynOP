//! Layer 4 (`synop-model`) Node-API v9 bindings (100% Rust `pub use` & Python parity across all 138 symbols):
//! - Universal HF config & 31-family `NativeArchitectureRegistry` (`NativeHfConfig`, `NativeBuiltArchitecture`, `NativeModelGraphBuilder`)
//! - Pure-Rust multilingual tokenizers (`NativeTokenizer`, `NativeByteLevelBpeTokenizer`, `NativeWordPieceTokenizer`, `NativeUnigramTokenizer`, `NativeTokenizerRegistry`)
//! - Multimodal `ModalityHash` (BLAKE2b-256), GATE-07 FP32 checks, `NativeActionSafetyBounds`, `NativeModalityPayload`, `NativeModalityCodecRegistry`, `NativeModalitySpanHeader`, `NativeEncoderProjectorBridge`
//! - Precision SSOT (`model_precision_scope_from_dtype`, `NativePrecisionMapManager`, `NativeKvCachePrecisionSpec`, `NativeQatStePolicy`, `model_all_quant_recipe_presets`)
//! - CoW `NativeModelStateContainer`, `NativeAdapterLayerWeights`, `NativeParamTransform`, `NativePathGlobMatcher`
//! - `NativeWeightBank`, `NativeAdapterBank`, `NativeBoundModelRuntime`, `NativeWeightKeyMapper`, `NativeShardedWeightManifest`
//! - Introspection & full 138-symbol catalog (`model_gpt2_byte_to_unicode`, `model_inspect_weight_source_bytes`, `model_parse_json_kind`, `model_list_builtin_recipe_specs`, `model_inspect_architecture_topology`, `model_architecture_catalog`)

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::DenseTensor;
use synop_dtype::StorageFormat;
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

use crate::foundation::parse_dtype;
use crate::{cpu_ctx, NativeTensor};

fn model_err(e: ModelError) -> Error {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::Fp32CoordPinViolation { .. } => Error::new(Status::InvalidArg, format!("{e:?}")),
        _ => Error::new(Status::GenericFailure, format!("{e:?}")),
    }
}

fn parse_net_role(name: &str) -> Result<NetRole> {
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
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown NetRole '{other}'"),
        )),
    }
}

fn parse_quant_preset(name: &str) -> Result<QuantRecipePreset> {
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
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown QuantRecipePreset '{other}'"),
        )),
    }
}

fn parse_modality_kind(name: &str) -> Result<ModalityKind> {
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
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown ModalityKind '{other}'"),
        )),
    }
}

// ============================================================================
// HfConfig, ArchitectureRegistry, BuiltArchitecture, Banks & Runtime
// ============================================================================

#[napi]
pub struct NativeHfConfig {
    inner: HfConfig,
}

#[napi]
impl NativeHfConfig {
    #[napi(factory)]
    pub fn from_json_str(json: String) -> Result<Self> {
        Ok(Self {
            inner: HfConfig::from_json_str(&json).map_err(model_err)?,
        })
    }
    #[napi(getter)]
    pub fn model_type(&self) -> String {
        self.inner.model_type.clone()
    }
    #[napi(getter)]
    pub fn architectures(&self) -> Vec<String> {
        self.inner.architectures.clone()
    }
    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size as u32
    }
    #[napi(getter)]
    pub fn hidden_size(&self) -> u32 {
        self.inner.hidden_size as u32
    }
    #[napi(getter)]
    pub fn intermediate_size(&self) -> u32 {
        self.inner.intermediate_size as u32
    }
    #[napi(getter)]
    pub fn num_hidden_layers(&self) -> u32 {
        self.inner.num_hidden_layers as u32
    }
    #[napi(getter)]
    pub fn num_attention_heads(&self) -> u32 {
        self.inner.num_attention_heads as u32
    }
    #[napi(getter)]
    pub fn num_key_value_heads(&self) -> u32 {
        self.inner.num_key_value_heads as u32
    }
    #[napi(getter)]
    pub fn rope_theta(&self) -> f64 {
        self.inner.rope_theta as f64
    }
    #[napi(getter)]
    pub fn rms_norm_eps(&self) -> f64 {
        self.inner.rms_norm_eps as f64
    }
}

#[napi(object)]
pub struct ModelCardInfo {
    pub model_id: String,
    pub arch_family: String,
    pub parameter_count_total: BigInt,
    pub parameter_count_tied_unique: BigInt,
    pub vocab_size: u32,
    pub max_context_len: u32,
    pub topology_fingerprint: BigInt,
    pub runtime_slot_count: u32,
    pub capabilities_bits: BigInt,
}

#[napi]
pub struct NativeWeightBank {
    pub(crate) inner: Arc<WeightBank>,
}

#[napi]
impl NativeWeightBank {
    #[napi(getter)]
    pub fn epoch(&self) -> BigInt {
        BigInt::from(self.inner.epoch())
    }
    #[napi(getter)]
    pub fn total_physical_bytes(&self) -> BigInt {
        BigInt::from(self.inner.total_physical_bytes())
    }
    #[napi]
    pub fn verify_complete(&self) -> Result<bool> {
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

#[napi]
pub struct NativeAdapterBank {
    pub(crate) inner: Arc<AdapterBank>,
}

#[napi]
impl NativeAdapterBank {
    #[napi(getter)]
    pub fn adapter_count(&self) -> u32 {
        self.inner.load_snapshot().adapter_count() as u32
    }

    #[napi]
    pub fn register_adapter(
        &self,
        adapter_id: u32,
        name: String,
        role: String,
        layers: Vec<&NativeAdapterLayerWeights>,
        kind: Option<String>,
    ) -> Result<BigInt> {
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "adapter_id must be > 0"))?;
        let r = parse_net_role(&role)?;
        let ak = match kind
            .as_deref()
            .unwrap_or("lora")
            .to_ascii_lowercase()
            .as_str()
        {
            "lora" => AdapterKind::LoRa,
            "dora" => AdapterKind::DoRa,
            "steering" => AdapterKind::Steering,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown AdapterKind '{other}' (expected lora/dora/steering)"),
                ))
            }
        };
        let lvec: Vec<AdapterLayerWeights> = layers.iter().map(|l| l.inner.clone()).collect();
        let slot = AdapterSlot::new(aid, name, ak, r, lvec).map_err(model_err)?;
        let epoch = self.inner.register_adapter(slot).map_err(model_err)?;
        Ok(BigInt::from(epoch))
    }

    #[napi]
    pub fn swap_active_adapter(&self, adapter_id: Option<u32>) -> Result<BigInt> {
        let aid = adapter_id
            .map(|v| {
                AdapterId::new(v)
                    .ok_or_else(|| Error::new(Status::InvalidArg, "adapter_id must be > 0"))
            })
            .transpose()?;
        let _scoped: ScopedAdapterOverlay = self.inner.scoped_overlay(aid).map_err(model_err)?;
        let epoch = self.inner.swap_active_adapter(aid).map_err(model_err)?;
        Ok(BigInt::from(epoch))
    }

    #[napi]
    pub fn unload_adapter(&self, adapter_id: u32) -> Result<BigInt> {
        let aid = AdapterId::new(adapter_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "adapter_id must be > 0"))?;
        let epoch = self.inner.unload_adapter(aid).map_err(model_err)?;
        Ok(BigInt::from(epoch))
    }
}

#[napi]
pub struct NativeBoundModelRuntime {
    pub(crate) inner: Arc<BoundModelRuntime>,
}

#[napi]
impl NativeBoundModelRuntime {
    #[napi(getter)]
    pub fn model_id(&self) -> String {
        self.inner.instance().card().model_id.to_string()
    }
    #[napi(getter)]
    pub fn adapter_count(&self) -> u32 {
        self.inner.adapter_bank().load_snapshot().adapter_count() as u32
    }
}

#[napi(object)]
pub struct PrecisionPathInfo {
    pub weight_format: String,
    pub forward_dtype: String,
    pub accum_dtype: String,
    pub fp32_coord_pinned: bool,
}

#[napi]
pub struct NativePrecisionMapManager {
    inner: PrecisionMapManager,
}

#[napi]
impl NativePrecisionMapManager {
    #[napi(getter)]
    pub fn guard_epoch(&self) -> BigInt {
        BigInt::from(self.inner.guard_epoch())
    }

    #[napi]
    pub fn resolve_path(&self, path_index: u32, role: Option<String>) -> Result<PrecisionPathInfo> {
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| Error::new(Status::InvalidArg, "invalid path_index"))?;
        let r = parse_net_role(role.as_deref().unwrap_or("backbone"))?;
        let e = self.inner.resolve_4domain(r, pid).map_err(model_err)?;
        Ok(PrecisionPathInfo {
            weight_format: format!("{:?}", e.weight_format),
            forward_dtype: e.activation_scope.forward_dtype.canonical_name().to_string(),
            accum_dtype: e.activation_scope.accum_dtype.canonical_name().to_string(),
            fp32_coord_pinned: e.fp32_coord_pinned,
        })
    }
}

#[napi]
pub struct NativeModelStateContainer {
    pub(crate) inner: StateBank,
}

#[napi]
impl NativeModelStateContainer {
    #[napi(getter)]
    pub fn slot_count(&self) -> u32 {
        self.inner.len() as u32
    }
    #[napi(getter)]
    pub fn epoch(&self) -> BigInt {
        BigInt::from(self.inner.stamp().epoch)
    }
    #[napi(getter)]
    pub fn generation(&self) -> BigInt {
        BigInt::from(self.inner.stamp().generation)
    }
    #[napi]
    pub fn advance_epoch(&mut self, expected_epoch: BigInt) -> Result<BigInt> {
        let next = self
            .inner
            .advance_epoch(expected_epoch.get_u64().1)
            .map_err(model_err)?;
        Ok(BigInt::from(next))
    }
    #[napi]
    pub fn insert_spiking(
        &mut self,
        role: String,
        slot_id: u32,
        membrane_potential: &NativeTensor,
    ) -> Result<()> {
        let r = parse_net_role(&role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "slot_id must be > 0"))?;
        let slot = SpikingStateSlot::new(membrane_potential.tensor_ref()?.clone(), None)
            .map_err(model_err)?;
        self.inner
            .insert_slot(
                StateSlotKey::new(r, sid, ModelStateSlotKind::Spiking),
                ModelStateSlot::Spiking(slot),
            )
            .map_err(model_err)?;
        Ok(())
    }
    #[napi]
    pub fn insert_world_latent(
        &mut self,
        role: String,
        slot_id: u32,
        latent_z: &NativeTensor,
        world_step: Option<BigInt>,
    ) -> Result<()> {
        let r = parse_net_role(&role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "slot_id must be > 0"))?;
        let slot = WorldLatentSlot::new(
            latent_z.tensor_ref()?.clone(),
            None,
            None,
            world_step.map_or(0u64, |b| b.get_u64().1),
        );
        self.inner
            .insert_slot(
                StateSlotKey::new(r, sid, ModelStateSlotKind::WorldLatent),
                ModelStateSlot::WorldLatent(slot),
            )
            .map_err(model_err)?;
        Ok(())
    }
    #[napi]
    pub fn insert_control_window(
        &mut self,
        role: String,
        slot_id: u32,
        obs_window: &NativeTensor,
        action_chunk: &NativeTensor,
        control_hz: Option<u32>,
        tick: Option<BigInt>,
    ) -> Result<()> {
        let r = parse_net_role(&role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "slot_id must be > 0"))?;
        let slot = ControlWindowSlot::new(
            obs_window.tensor_ref()?.clone(),
            action_chunk.tensor_ref()?.clone(),
            None,
            control_hz.unwrap_or(50),
            tick.map_or(0u64, |b| b.get_u64().1),
        )
        .map_err(model_err)?;
        self.inner
            .insert_slot(
                StateSlotKey::new(r, sid, ModelStateSlotKind::ControlWindow),
                ModelStateSlot::ControlWindow(slot),
            )
            .map_err(model_err)?;
        Ok(())
    }
    #[napi]
    pub fn insert_denoising_trajectory(
        &mut self,
        role: String,
        slot_id: u32,
        noisy_latent: &NativeTensor,
        total_steps: Option<u32>,
    ) -> Result<()> {
        let r = parse_net_role(&role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "slot_id must be > 0"))?;
        let slot =
            DenoisingTrajectorySlot::new(noisy_latent.tensor_ref()?.clone(), total_steps.unwrap_or(10))
                .map_err(model_err)?;
        self.inner
            .insert_slot(
                StateSlotKey::new(r, sid, ModelStateSlotKind::DenoisingTrajectory),
                ModelStateSlot::DenoisingTrajectory(slot),
            )
            .map_err(model_err)?;
        Ok(())
    }
    #[napi]
    pub fn insert_discrete_diffusion(
        &mut self,
        role: String,
        slot_id: u32,
        prompt_tokens: Vec<u32>,
        gen_len: Option<u32>,
        mask_token_id: Option<u32>,
        total_steps: Option<u32>,
    ) -> Result<u32> {
        let ctx = cpu_ctx()?;
        let r = parse_net_role(&role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "slot_id must be > 0"))?;
        let slot = DiscreteDiffusionStateSlot::new(
            &prompt_tokens,
            gen_len.unwrap_or(8) as usize,
            mask_token_id.unwrap_or(0),
            total_steps.unwrap_or(4),
            ctx.device().handle(),
        )
        .map_err(model_err)?;
        let rem = slot.remaining_masks() as u32;
        self.inner
            .insert_slot(
                StateSlotKey::new(r, sid, ModelStateSlotKind::DiscreteDiffusion),
                ModelStateSlot::DiscreteDiffusion(slot),
            )
            .map_err(model_err)?;
        Ok(rem)
    }
    #[napi]
    pub fn insert_calibration_stats(
        &mut self,
        role: String,
        slot_id: u32,
        amax_tensor: &NativeTensor,
    ) -> Result<()> {
        let r = parse_net_role(&role)?;
        let sid = StateSlotId::new(slot_id)
            .ok_or_else(|| Error::new(Status::InvalidArg, "slot_id must be > 0"))?;
        let slot = CalibrationStatsSlot::from_fp8_amax(amax_tensor.tensor_ref()?.clone());
        self.inner
            .insert_slot(
                StateSlotKey::new(r, sid, ModelStateSlotKind::CalibrationAndStats),
                ModelStateSlot::CalibrationAndStats(slot),
            )
            .map_err(model_err)?;
        Ok(())
    }
    #[napi]
    pub fn fork_branch(&self, deep: Option<bool>) -> Result<Self> {
        let ctx = cpu_ctx()?;
        let d = deep.unwrap_or(false);
        let policy = if d {
            StateForkPolicy::DeepDetachSequence
        } else {
            StateForkPolicy::ZeroCopyCowAll
        };
        let forked = self
            .inner
            .fork_branch(policy, if d { Some(&ctx) } else { None })
            .map_err(model_err)?;
        Ok(Self { inner: forked })
    }
}

#[napi]
pub struct NativeBuiltArchitecture {
    inner: BuiltArchitecture,
}

#[napi]
impl NativeBuiltArchitecture {
    #[napi(getter)]
    pub fn family_name(&self) -> String {
        self.inner.family_name.to_string()
    }
    #[napi(getter)]
    pub fn model_type(&self) -> String {
        self.inner.model_type.clone()
    }
    #[napi(getter)]
    pub fn param_count(&self) -> u32 {
        self.inner.instance.unified_paths().len() as u32
    }
    #[napi(getter)]
    pub fn subnet_count(&self) -> u32 {
        self.inner.instance.registry().subnets().len() as u32
    }
    #[napi]
    pub fn map_hf_key(&self, hf_key: String) -> Option<String> {
        self.inner.key_mapper.map_hf_to_synop(&hf_key)
    }
    #[napi]
    pub fn param_paths(&self) -> Vec<String> {
        self.inner
            .instance
            .unified_paths()
            .params()
            .iter()
            .map(|p| p.local_path.to_string())
            .collect()
    }
    #[napi]
    pub fn forward(&self, x: &NativeTensor, entry_role: Option<String>) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let role = parse_net_role(entry_role.as_deref().unwrap_or("backbone"))?;
        let mut init = BTreeMap::new();
        init.insert(
            role,
            TensorPacket::single(TensorPacket::PORT_INPUT, x.tensor_ref()?.clone()),
        );
        let outs =
            ModelExecutor::forward_dag_ports_for_adapter(&self.inner.instance, &ctx, &init, None)
                .map_err(model_err)?;
        let pkt = outs
            .get(&NetRole::LM_HEAD)
            .or_else(|| outs.values().last())
            .ok_or_else(|| Error::from_reason("forward_dag produced no output packets"))?;
        let t = pkt
            .get(TensorPacket::PORT_OUTPUT)
            .or_else(|| pkt.iter().next().map(|(_, v)| v))
            .ok_or_else(|| Error::from_reason("output packet has no tensors"))?;
        Ok(NativeTensor::from_inner(t.clone()))
    }
    #[napi]
    pub fn precision_manager(&self, preset: Option<String>) -> Result<NativePrecisionMapManager> {
        let p = parse_quant_preset(preset.as_deref().unwrap_or("mixed_bf16"))?;
        let reg = Arc::clone(self.inner.instance.registry());
        let mut defaults = BTreeMap::new();
        for sub in reg.subnets() {
            let entry = p.into_entry(sub.role, None, None, None).map_err(model_err)?;
            defaults.insert(sub.role, entry);
        }
        let mgr = PrecisionMapManager::new(reg, defaults, Vec::new()).map_err(model_err)?;
        Ok(NativePrecisionMapManager { inner: mgr })
    }
    #[napi]
    pub fn card(&self) -> ModelCardInfo {
        let c = self.inner.instance.card();
        let cfg = self.inner.instance.config();
        ModelCardInfo {
            model_id: c.model_id.to_string(),
            arch_family: format!("{:?}", c.arch_family),
            parameter_count_total: BigInt::from(c.parameter_count_total),
            parameter_count_tied_unique: BigInt::from(c.parameter_count_tied_unique),
            vocab_size: c.vocab_size as u32,
            max_context_len: c.max_context_len as u32,
            topology_fingerprint: BigInt::from(c.topology_fingerprint),
            runtime_slot_count: c.runtime_slot_count as u32,
            capabilities_bits: BigInt::from(cfg.capabilities.0 as u64),
        }
    }
    #[napi]
    pub fn create_weight_bank(&self) -> Result<NativeWeightBank> {
        let ctx = cpu_ctx()?;
        let reg: Arc<NetRegistry> = Arc::clone(self.inner.instance.registry());
        let mut pairs = Vec::new();
        for p in reg.path_registry().params() {
            let dims: Vec<i64> = p.shape.iter().map(|&d| d as i64).collect();
            let t = DenseTensor::zeros_f32(&ctx, &dims)
                .map_err(|e| Error::from_reason(format!("{e:?}")))?;
            pairs.push((p.id, t));
        }
        let binder = WeightBufferBinder::new(reg);
        let bank = binder
            .bind_batch_tensors(&pairs, Vec::new(), 1)
            .map_err(model_err)?;
        Ok(NativeWeightBank {
            inner: Arc::new(bank),
        })
    }
    #[napi]
    pub fn create_adapter_bank(
        &self,
        weight_bank: &NativeWeightBank,
        max_resident: Option<u32>,
    ) -> Result<NativeAdapterBank> {
        let reg = Arc::clone(self.inner.instance.registry());
        let inner = AdapterBank::new(
            reg,
            Arc::clone(&weight_bank.inner),
            None,
            max_resident.unwrap_or(64) as usize,
        )
        .map_err(model_err)?;
        Ok(NativeAdapterBank {
            inner: Arc::new(inner),
        })
    }
    #[napi]
    pub fn create_bound_runtime(
        &self,
        adapter_bank: &NativeAdapterBank,
    ) -> Result<NativeBoundModelRuntime> {
        let inst = Arc::new(self.inner.instance.clone());
        let rt = BoundModelRuntime::new(inst, Arc::clone(&adapter_bank.inner)).map_err(model_err)?;
        Ok(NativeBoundModelRuntime {
            inner: Arc::new(rt),
        })
    }
    #[napi]
    pub fn state_container(&self) -> Result<NativeModelStateContainer> {
        let reg = Arc::clone(self.inner.instance.registry());
        let inner = ModelStateContainer::from_entries(reg, Vec::new()).map_err(model_err)?;
        Ok(NativeModelStateContainer { inner })
    }
}

#[napi]
pub struct NativeArchitectureRegistry {
    inner: ArchitectureRegistry,
}

#[napi]
impl NativeArchitectureRegistry {
    #[napi(factory)]
    pub fn with_builtins() -> Self {
        Self {
            inner: ArchitectureRegistry::with_builtin_recipes(),
        }
    }
    #[napi(getter)]
    pub fn recipe_count(&self) -> u32 {
        self.inner.recipe_count() as u32
    }
    #[napi]
    pub fn supports_model_type(&self, model_type: String) -> bool {
        let json = format!(r#"{{"model_type":"{model_type}"}}"#);
        HfConfig::from_json_str(&json)
            .ok()
            .and_then(|cfg| self.inner.find_for(&cfg))
            .is_some()
    }
    #[napi]
    pub fn build_from_json(
        &self,
        config_json: String,
        seed: Option<BigInt>,
    ) -> Result<NativeBuiltArchitecture> {
        let ctx = cpu_ctx()?;
        let built = self
            .inner
            .build_from_json(&ctx, &config_json, seed.map_or(42u64, |b| b.get_u64().1))
            .map_err(model_err)?;
        Ok(NativeBuiltArchitecture { inner: built })
    }
    #[napi]
    pub fn build_from_config(
        &self,
        cfg: &NativeHfConfig,
        seed: Option<BigInt>,
    ) -> Result<NativeBuiltArchitecture> {
        let ctx = cpu_ctx()?;
        let built = self
            .inner
            .build_from_config(&ctx, &cfg.inner, seed.map_or(42u64, |b| b.get_u64().1))
            .map_err(model_err)?;
        Ok(NativeBuiltArchitecture { inner: built })
    }
}

// ============================================================================
// Pure-Rust Multilingual Tokenizer
// ============================================================================

#[napi]
pub struct NativeTokenizer {
    inner: Arc<dyn TokenizerBackend>,
}

#[napi]
impl NativeTokenizer {
    #[napi(factory)]
    pub fn from_hf_tokenizer_json(json_str: String) -> Result<Self> {
        let inner = TokenizerLoader::from_hf_tokenizer_json(&json_str).map_err(model_err)?;
        Ok(Self { inner })
    }
    #[napi(getter)]
    pub fn algorithm_name(&self) -> String {
        self.inner.algorithm_name().to_string()
    }
    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size() as u32
    }
    #[napi]
    pub fn token_to_id(&self, token: String) -> Option<u32> {
        self.inner.token_to_id(&token)
    }
    #[napi]
    pub fn id_to_token(&self, id: u32) -> Option<String> {
        self.inner.id_to_token(id).map(ToString::to_string)
    }
    #[napi]
    pub fn is_special_token(&self, id: u32) -> bool {
        self.inner.is_special_token(id)
    }
    #[napi]
    pub fn encode(&self, text: String, add_special_tokens: Option<bool>) -> Result<Vec<u32>> {
        self.inner
            .encode(&text, add_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
    #[napi]
    pub fn decode(&self, ids: Vec<u32>, skip_special_tokens: Option<bool>) -> Result<String> {
        self.inner
            .decode(&ids, skip_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
}

// ============================================================================
// ModalityHash, PrecisionScope, ActionSafetyBounds, AdapterLayerWeights, ParamTransform
// ============================================================================

#[napi]
pub fn model_modality_requires_fp32_coords(kind: String) -> Result<bool> {
    Ok(parse_modality_kind(&kind)?.requires_fp32_coords())
}

#[napi]
pub fn model_modality_hash(
    kind: String,
    codec_id: u32,
    shape: Vec<i64>,
    dtype_name: String,
    raw_bytes: Buffer,
) -> Result<Buffer> {
    let mk = parse_modality_kind(&kind)?;
    let dt = parse_dtype(&dtype_name)?;
    let h = ModalityHash::from_payload_bytes(
        mk,
        codec_id,
        &shape,
        StorageFormat::Dense(dt),
        raw_bytes.as_ref(),
    );
    Ok(Buffer::from(h.digest.to_vec()))
}

#[napi]
pub fn model_blake2b_256(data: Buffer, personalization: Option<Buffer>) -> Result<Buffer> {
    let mut h = if let Some(p) = personalization {
        if p.len() != 16 {
            return Err(Error::new(
                Status::InvalidArg,
                "personalization must be exactly 16 bytes",
            ));
        }
        let mut arr = [0u8; 16];
        arr.copy_from_slice(p.as_ref());
        Blake2b256::with_personalization(Some(&arr))
    } else {
        Blake2b256::new()
    };
    h.update(data.as_ref());
    Ok(Buffer::from(h.finalize().to_vec()))
}

#[napi(object)]
pub struct PrecisionScopeInfo {
    pub forward_dtype: String,
    pub backward_dtype: String,
    pub accum_dtype: String,
    pub norm_accum_dtype: String,
    pub softmax_accum_dtype: String,
    pub residual_dtype: String,
    pub allow_tf32: bool,
    pub allow_fp8_gemm: bool,
}

#[napi]
pub fn model_precision_scope_from_dtype(forward_dtype: String) -> Result<PrecisionScopeInfo> {
    let dt = parse_dtype(&forward_dtype)?;
    let sc = PrecisionScope::from_layer0_policy(dt);
    Ok(PrecisionScopeInfo {
        forward_dtype: sc.forward_dtype.canonical_name().to_string(),
        backward_dtype: sc.backward_dtype.canonical_name().to_string(),
        accum_dtype: sc.accum_dtype.canonical_name().to_string(),
        norm_accum_dtype: sc.norm_accum_dtype.canonical_name().to_string(),
        softmax_accum_dtype: sc.softmax_accum_dtype.canonical_name().to_string(),
        residual_dtype: sc.residual_dtype.canonical_name().to_string(),
        allow_tf32: sc.allow_tf32,
        allow_fp8_gemm: sc.allow_fp8_gemm,
    })
}

#[napi]
pub fn model_all_quant_recipe_presets() -> Vec<String> {
    [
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
    .iter()
    .map(|s| (*s).to_string())
    .collect()
}

#[napi]
pub struct NativeActionSafetyBounds {
    inner: ActionSafetyBounds,
}

#[napi]
impl NativeActionSafetyBounds {
    #[napi(constructor)]
    pub fn new(
        lower: Float32Array,
        upper: Float32Array,
        max_abs_delta: Option<f64>,
    ) -> Result<Self> {
        let inner = ActionSafetyBounds::new(
            lower.as_ref().to_vec(),
            upper.as_ref().to_vec(),
            max_abs_delta.map(|v| v as f32),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }
    #[napi]
    pub fn clamp_action_chunk(
        &self,
        chunk: &NativeTensor,
        prev_action: Option<Float32Array>,
    ) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        let pa = prev_action.as_ref().map(|a| a.as_ref());
        Ok(NativeTensor::from_inner(
            self.inner
                .clamp_action_chunk(&ctx, chunk.tensor_ref()?, pa)
                .map_err(model_err)?,
        ))
    }
}

#[napi]
pub struct NativeAdapterLayerWeights {
    inner: AdapterLayerWeights,
}

#[napi]
impl NativeAdapterLayerWeights {
    #[napi(factory)]
    pub fn lora(
        path_index: u32,
        lora_a: &NativeTensor,
        lora_b: &NativeTensor,
        rank: u32,
        alpha: Option<f64>,
    ) -> Result<Self> {
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| Error::new(Status::InvalidArg, "invalid path_index"))?;
        let la = lora_a.tensor_ref()?;
        let lb = lora_b.tensor_ref()?;
        let spec = AdapterWeightSpec::lora(
            pid,
            rank as u16,
            la.dims()[1] as u32,
            lb.dims()[0] as u32,
            alpha.unwrap_or(16.0) as f32,
            synop_dtype::ScalarDType::F32,
        );
        Ok(Self {
            inner: AdapterLayerWeights::new_lora(spec, la.clone(), lb.clone()).map_err(model_err)?,
        })
    }

    #[napi(factory)]
    pub fn steering(
        path_index: u32,
        vector: &NativeTensor,
        alpha: Option<f64>,
    ) -> Result<Self> {
        let pid = ParamPathId::from_dense_index(path_index as usize)
            .ok_or_else(|| Error::new(Status::InvalidArg, "invalid path_index"))?;
        let vr = vector.tensor_ref()?;
        let spec = AdapterWeightSpec::steering(
            pid,
            vr.dims()[0] as u32,
            alpha.unwrap_or(1.0) as f32,
            synop_dtype::ScalarDType::F32,
        );
        Ok(Self {
            inner: AdapterLayerWeights::new_steering(spec, vr.clone()).map_err(model_err)?,
        })
    }

    #[napi]
    pub fn apply(&self, base_weight: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .compose_onto_base(&ctx, base_weight.tensor_ref()?)
                .map_err(model_err)?,
        ))
    }
}

#[napi]
pub struct NativePathGlobMatcher {
    inner: PathGlobMatcher,
}

#[napi]
impl NativePathGlobMatcher {
    #[napi(constructor)]
    pub fn new(pattern: String) -> Result<Self> {
        Ok(Self {
            inner: PathGlobMatcher::compile(&pattern).map_err(model_err)?,
        })
    }
    #[napi(getter)]
    pub fn pattern(&self) -> String {
        self.inner.pattern().to_string()
    }
    #[napi]
    pub fn matches(&self, path: String) -> bool {
        self.inner.matches(&path)
    }
}

#[napi]
pub struct NativeParamTransform {
    inner: ParamTransform,
}

#[napi]
impl NativeParamTransform {
    #[napi(factory)]
    pub fn weight_norm(
        magnitude_g: &NativeTensor,
        dim: Option<i32>,
        eps: Option<f64>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ParamTransform::WeightNorm {
                dim: dim.unwrap_or(0) as i8,
                eps: eps.unwrap_or(1e-12) as f32,
                magnitude_g: magnitude_g.tensor_ref()?.clone(),
            },
        })
    }

    #[napi(factory)]
    pub fn spectral_norm(
        u_vec: &NativeTensor,
        power_iterations: Option<u32>,
        eps: Option<f64>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ParamTransform::SpectralNorm {
                power_iterations: power_iterations.unwrap_or(1) as u8,
                eps: eps.unwrap_or(1e-12) as f32,
                u_vec: u_vec.tensor_ref()?.clone(),
            },
        })
    }

    #[napi(factory)]
    pub fn semi_structured_2to4(
        mask_2_4: &NativeTensor,
        inner_axis: Option<u32>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ParamTransform::SemiStructured2To4 {
                mask_2_4: mask_2_4.tensor_ref()?.clone(),
                inner_axis: inner_axis.unwrap_or(1) as u8,
            },
        })
    }

    #[napi(factory)]
    pub fn scale_shift(
        scale: &NativeTensor,
        shift: Option<&NativeTensor>,
        axis: Option<i32>,
    ) -> Result<Self> {
        let sh = match shift {
            Some(s) => Some(s.tensor_ref()?.clone()),
            None => None,
        };
        Ok(Self {
            inner: ParamTransform::ScaleShift {
                scale: scale.tensor_ref()?.clone(),
                shift: sh,
                axis: axis.unwrap_or(0) as i8,
            },
        })
    }

    #[napi]
    pub fn apply(&self, weight: &NativeTensor) -> Result<NativeTensor> {
        let ctx = cpu_ctx()?;
        Ok(NativeTensor::from_inner(
            self.inner
                .apply(&ctx, weight.tensor_ref()?)
                .map_err(model_err)?,
        ))
    }
}

// ============================================================================
// Pure-Rust Tokenizers (ByteLevelBPE, WordPiece, Unigram, TokenizerRegistry)
// ============================================================================

#[napi]
pub fn model_gpt2_byte_to_unicode() -> Vec<String> {
    let (b2u, _) = rust_gpt2_byte_to_unicode();
    b2u.iter().map(|c| c.to_string()).collect()
}

#[napi(object)]
pub struct ModelBpeMergePair {
    pub left: String,
    pub right: String,
}

#[napi]
pub struct NativeByteLevelBpeTokenizer {
    inner: ByteLevelBpeTokenizer,
}

#[napi]
impl NativeByteLevelBpeTokenizer {
    #[napi(constructor)]
    pub fn new(
        vocab: HashMap<String, u32>,
        merges: Option<Vec<ModelBpeMergePair>>,
        special_tokens: Option<Vec<u32>>,
    ) -> Result<Self> {
        let merge_pairs: Vec<(String, String)> = merges
            .unwrap_or_default()
            .into_iter()
            .map(|p| (p.left, p.right))
            .collect();
        let specials = special_tokens.unwrap_or_default();
        let inner = ByteLevelBpeTokenizer::new(
            vocab,
            &merge_pairs,
            &specials,
            SpecialTokenIds::default(),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size() as u32
    }

    #[napi]
    pub fn encode(&self, text: String, add_special_tokens: Option<bool>) -> Result<Vec<u32>> {
        self.inner
            .encode(&text, add_special_tokens.unwrap_or(false))
            .map_err(model_err)
    }

    #[napi]
    pub fn decode(&self, ids: Vec<u32>, skip_special_tokens: Option<bool>) -> Result<String> {
        self.inner
            .decode(&ids, skip_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
}

#[napi]
pub struct NativeWordPieceTokenizer {
    inner: WordPieceTokenizer,
}

#[napi]
impl NativeWordPieceTokenizer {
    #[napi(constructor)]
    pub fn new(
        vocab: HashMap<String, u32>,
        continuing_prefix: Option<String>,
        special_tokens: Option<Vec<u32>>,
        lowercase: Option<bool>,
    ) -> Result<Self> {
        let specials = special_tokens.unwrap_or_default();
        let inner = WordPieceTokenizer::new(
            vocab,
            continuing_prefix.as_deref().unwrap_or("##"),
            &specials,
            SpecialTokenIds::default(),
            lowercase.unwrap_or(true),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size() as u32
    }

    #[napi]
    pub fn encode(&self, text: String, add_special_tokens: Option<bool>) -> Result<Vec<u32>> {
        self.inner
            .encode(&text, add_special_tokens.unwrap_or(false))
            .map_err(model_err)
    }

    #[napi]
    pub fn decode(&self, ids: Vec<u32>, skip_special_tokens: Option<bool>) -> Result<String> {
        self.inner
            .decode(&ids, skip_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
}

#[napi(object)]
pub struct ModelUnigramPiece {
    pub piece: String,
    pub score: f64,
}

#[napi]
pub struct NativeUnigramTokenizer {
    inner: UnigramTokenizer,
}

#[napi]
impl NativeUnigramTokenizer {
    #[napi(constructor)]
    pub fn new(
        pieces: Vec<ModelUnigramPiece>,
        special_tokens: Option<Vec<u32>>,
        add_dummy_prefix: Option<bool>,
    ) -> Result<Self> {
        let piece_pairs: Vec<(String, f64)> =
            pieces.into_iter().map(|p| (p.piece, p.score)).collect();
        let specials = special_tokens.unwrap_or_default();
        let inner = UnigramTokenizer::new(
            piece_pairs,
            &specials,
            SpecialTokenIds::default(),
            add_dummy_prefix.unwrap_or(true),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn vocab_size(&self) -> u32 {
        self.inner.vocab_size() as u32
    }

    #[napi]
    pub fn encode(&self, text: String, add_special_tokens: Option<bool>) -> Result<Vec<u32>> {
        self.inner
            .encode(&text, add_special_tokens.unwrap_or(false))
            .map_err(model_err)
    }

    #[napi]
    pub fn decode(&self, ids: Vec<u32>, skip_special_tokens: Option<bool>) -> Result<String> {
        self.inner
            .decode(&ids, skip_special_tokens.unwrap_or(true))
            .map_err(model_err)
    }
}

#[napi]
pub struct NativeTokenizerRegistry {
    inner: TokenizerRegistry,
}

impl Default for NativeTokenizerRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeTokenizerRegistry {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: TokenizerRegistry::new(),
        }
    }

    #[napi]
    pub fn load_hf_tokenizer_json(&self, json_str: String) -> Result<NativeTokenizer> {
        let inner = self
            .inner
            .load_hf_tokenizer_json(&json_str)
            .map_err(model_err)?;
        Ok(NativeTokenizer { inner })
    }
}

// ============================================================================
// Weight Key Mapper, Sharded Manifest, QAT STE Policy & Modality Codecs
// ============================================================================

#[napi]
pub struct NativeWeightKeyMapper {
    inner: WeightKeyMapper,
}

impl Default for NativeWeightKeyMapper {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeWeightKeyMapper {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: WeightKeyMapper::new(),
        }
    }

    #[napi]
    pub fn add_exact(&mut self, hf_key: String, synop_key: String) {
        self.inner.add_exact(hf_key, synop_key);
    }

    #[napi]
    pub fn add_prefix(&mut self, hf_prefix: String, synop_prefix: String) {
        self.inner.add_prefix(hf_prefix, synop_prefix);
    }

    #[napi(getter)]
    pub fn rule_count(&self) -> u32 {
        let rules: &[WeightKeyRule] = self.inner.rules();
        rules.len() as u32
    }

    #[napi]
    pub fn map_hf_to_synop(&self, hf_key: String) -> Option<String> {
        self.inner.map_hf_to_synop(&hf_key)
    }

    #[napi]
    pub fn map_synop_to_hf(&self, synop_key: String) -> Option<String> {
        self.inner.map_synop_to_hf(&synop_key)
    }

    #[napi]
    pub fn remap_hf_keys(&self, hf_keys: Vec<String>) -> BTreeMap<String, String> {
        let refs: Vec<&str> = hf_keys.iter().map(String::as_str).collect();
        self.inner.remap_hf_keys(&refs)
    }
}

#[napi]
pub struct NativeShardedWeightManifest {
    inner: ShardedWeightManifest,
}

#[napi]
impl NativeShardedWeightManifest {
    #[napi(constructor)]
    pub fn new(
        format_family: String,
        shard_paths: Vec<String>,
        shard_byte_sizes: Vec<BigInt>,
        shard_digests: Vec<Buffer>,
    ) -> Result<Self> {
        let sizes: Vec<u64> = shard_byte_sizes
            .into_iter()
            .map(|b| b.get_u64().1)
            .collect();
        let mut digests = Vec::with_capacity(shard_digests.len());
        for d in shard_digests {
            if d.len() != 32 {
                return Err(Error::new(
                    Status::InvalidArg,
                    "each shard digest must be 32 bytes",
                ));
            }
            let mut arr = [0u8; 32];
            arr.copy_from_slice(d.as_ref());
            digests.push(arr);
        }
        let path_refs: Vec<&str> = shard_paths.iter().map(String::as_str).collect();
        let inner = ShardedWeightManifest::new(
            format_family,
            &path_refs,
            sizes,
            digests,
            Vec::new(),
        )
        .map_err(model_err)?;
        Ok(Self { inner })
    }

    #[napi(getter)]
    pub fn shard_count(&self) -> u32 {
        self.inner.shard_rel_paths().len() as u32
    }

    #[napi(getter)]
    pub fn manifest_fingerprint(&self) -> BigInt {
        BigInt::from(self.inner.manifest_fingerprint())
    }
}

#[napi]
pub struct NativeQatStePolicy {
    inner: QatStePolicy,
}

#[napi]
impl NativeQatStePolicy {
    #[napi(constructor)]
    pub fn new(
        dual_axis: Option<bool>,
        stochastic_bwd_rounding: Option<bool>,
        clamp_grad_outside_range: Option<bool>,
    ) -> Self {
        Self {
            inner: QatStePolicy {
                surrogate: SurrogateKind::StraightThrough,
                mode: if dual_axis.unwrap_or(false) {
                    QatStePolicy::MODE_DUAL_AXIS_STE
                } else {
                    QatStePolicy::MODE_WEIGHT_ONLY_STE
                },
                stochastic_bwd_rounding: stochastic_bwd_rounding.unwrap_or(false),
                clamp_grad_outside_range: clamp_grad_outside_range.unwrap_or(true),
                _pad: 0,
            },
        }
    }

    #[napi(getter)]
    pub fn is_dual_axis(&self) -> bool {
        self.inner.mode == QatStePolicy::MODE_DUAL_AXIS_STE
    }

    #[napi(getter)]
    pub fn stochastic_bwd_rounding(&self) -> bool {
        self.inner.stochastic_bwd_rounding
    }

    #[napi(getter)]
    pub fn clamp_grad_outside_range(&self) -> bool {
        self.inner.clamp_grad_outside_range
    }
}

#[napi]
pub struct NativeModalityPayload {
    inner: ModalityPayload,
}

#[napi]
impl NativeModalityPayload {
    #[napi(constructor)]
    pub fn new(kind: String, primary: &NativeTensor) -> Result<Self> {
        let mk = parse_modality_kind(&kind)?;
        let inner = ModalityPayload::new(mk, primary.tensor_ref()?.clone()).map_err(model_err)?;
        Ok(Self { inner })
    }

    #[napi]
    pub fn validate(&self) -> Result<bool> {
        self.inner.validate().map_err(model_err)?;
        Ok(true)
    }

    #[napi(getter)]
    pub fn kind(&self) -> String {
        format!("{:?}", self.inner.kind)
    }
}

#[napi]
pub struct NativeModalityCodecRegistry {
    inner: ModalityCodecRegistry,
}

impl Default for NativeModalityCodecRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl NativeModalityCodecRegistry {
    #[napi(constructor)]
    pub fn new() -> Self {
        Self {
            inner: ModalityCodecRegistry::new(),
        }
    }

    #[napi]
    pub fn register_dense_f32_input(
        &self,
        id: u32,
        kind: String,
        feature_dim: u32,
    ) -> Result<()> {
        let mk = parse_modality_kind(&kind)?;
        let codec: Arc<dyn ModalityInputCodec> =
            Arc::new(DenseF32ModalityCodec::new(id, mk, feature_dim as usize));
        self.inner.register_input(codec).map_err(model_err)
    }

    #[napi]
    pub fn has_input_codec(&self, kind: String) -> Result<bool> {
        let mk = parse_modality_kind(&kind)?;
        Ok(self.inner.input_codec(mk).is_ok())
    }
}

// ============================================================================
// Weight Source Inspection, JSON Kind & Builtin Architecture Recipe Specs
// ============================================================================

#[napi(object)]
pub struct ModelWeightSourceInfo {
    pub format_family: String,
    pub total_bytes: BigInt,
    pub entry_count: u32,
}

#[napi]
pub fn model_inspect_weight_source_bytes(
    arch: &NativeBuiltArchitecture,
    format: String,
    raw: Buffer,
) -> Result<ModelWeightSourceInfo> {
    let ctx = cpu_ctx()?;
    let reg = arch.inner.instance.registry();
    match format.to_ascii_lowercase().as_str() {
        "safetensors" => {
            let src =
                SafetensorsWeightSource::from_bytes(reg, "mem.safetensors", raw.as_ref(), &ctx)
                    .map_err(model_err)?;
            Ok(ModelWeightSourceInfo {
                format_family: src.manifest().format_family().to_string(),
                total_bytes: BigInt::from(src.manifest().total_bytes()),
                entry_count: src.manifest().entries().len() as u32,
            })
        }
        "gguf" => {
            let src = GgufWeightSource::from_bytes(reg, "mem.gguf", raw.as_ref())
                .map_err(model_err)?;
            Ok(ModelWeightSourceInfo {
                format_family: src.manifest().format_family().to_string(),
                total_bytes: BigInt::from(src.manifest().total_bytes()),
                entry_count: src.manifest().entries().len() as u32,
            })
        }
        other => Err(Error::new(
            Status::InvalidArg,
            format!("unknown weight source format '{other}' (expected safetensors/gguf)"),
        )),
    }
}

#[napi]
pub fn model_parse_json_kind(json_str: String) -> Result<String> {
    let v = JsonValue::parse(&json_str).map_err(model_err)?;
    Ok(match v {
        JsonValue::Null => "null",
        JsonValue::Bool(_) => "bool",
        JsonValue::Number(_) => "number",
        JsonValue::String(_) => "string",
        JsonValue::Array(_) => "array",
        JsonValue::Object(_) => "object",
    }
    .to_string())
}

#[napi(object)]
pub struct ModelRecipeSpecInfo {
    pub family_name: String,
    pub supported_model_types: Vec<String>,
}

#[napi]
pub fn model_list_builtin_recipe_specs() -> Vec<ModelRecipeSpecInfo> {
    let recipes: [&dyn ModelArchitectureRecipe; 31] = [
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
    recipes
        .into_iter()
        .map(|r| ModelRecipeSpecInfo {
            family_name: r.family_name().to_string(),
            supported_model_types: r
                .supported_model_types()
                .iter()
                .map(|s| (*s).to_string())
                .collect(),
        })
        .collect()
}

// ============================================================================
// ModelGraphBuilder, KvCachePrecisionSpec, Modality Bridges & Topology Introspection
// ============================================================================

#[napi(object)]
pub struct ModelGraphBuildSummary {
    pub model_id: String,
    pub subnet_count: u32,
    pub param_count: u32,
    pub edge_count: u32,
    pub port_binding_count: u32,
    pub role_capabilities_bits: BigInt,
    pub param_paths: Vec<String>,
}

#[napi]
pub struct NativeModelGraphBuilder {
    inner: Option<ModelGraphBuilder>,
}

#[napi]
impl NativeModelGraphBuilder {
    #[napi(constructor)]
    pub fn new(model_id: Option<String>, hidden_size: Option<u32>) -> Result<Self> {
        let dev = cpu_ctx()?.device().handle();
        let cfg = ModelConfig::simple_decoder(32, hidden_size.unwrap_or(16), 1, 2);
        let card = ModelCard::new(
            model_id.unwrap_or_else(|| "custom_dag".to_string()),
            "v1",
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities(0),
        );
        let b = ModelGraphBuilder::new(cfg, dev)
            .map_err(model_err)?
            .with_card(card);
        Ok(Self { inner: Some(b) })
    }

    #[napi]
    pub fn add_linear_subnet(
        &mut self,
        role: String,
        in_features: u32,
        out_features: u32,
        seed: Option<BigInt>,
    ) -> Result<()> {
        let ctx = cpu_ctx()?;
        let mut rng = synop_nn::SplitMix64::new(seed.map_or(42u64, |b| b.get_u64().1));
        let lin = Arc::new(
            synop_nn::Linear::new(&ctx, in_features as usize, out_features as usize, &mut rng)
                .map_err(|e| Error::from_reason(format!("{e:?}")))?,
        );
        let b = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("ModelGraphBuilder already built"))?;
        let b = b
            .add_unary_subnet(parse_net_role(&role)?, lin)
            .map_err(model_err)?;
        self.inner = Some(b);
        Ok(())
    }

    #[napi]
    pub fn connect_ports(
        &mut self,
        src_role: String,
        src_port: String,
        dst_role: String,
        dst_port: String,
    ) -> Result<()> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("ModelGraphBuilder already built"))?;
        let b = b
            .connect_ports(
                parse_net_role(&src_role)?,
                src_port,
                parse_net_role(&dst_role)?,
                dst_port,
            )
            .map_err(model_err)?;
        self.inner = Some(b);
        Ok(())
    }

    #[napi]
    pub fn pin_fp32_coord_path(&mut self, canonical_path: String) -> Result<()> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("ModelGraphBuilder already built"))?;
        self.inner = Some(b.pin_fp32_coord_path(canonical_path));
        Ok(())
    }

    #[napi]
    pub fn build_summary(&mut self) -> Result<ModelGraphBuildSummary> {
        let b = self
            .inner
            .take()
            .ok_or_else(|| Error::from_reason("ModelGraphBuilder already built"))?;
        let inst: ModelResult<ModelInstance> = b.build();
        let inst = inst.map_err(model_err)?;
        let reg: &NetRegistry = inst.registry();
        let path_reg: &PathRegistry = reg.path_registry();
        let subnets: &[SubnetDescriptor] = reg.subnets();
        let params: &[ParamDescriptor] = path_reg.params();
        let edges: &[TopologyEdge] = reg.edges();
        let bindings: &[PortEdgeBinding] = reg.port_bindings();
        let caps: ModelRoleCapabilities = inst.card().capabilities;

        Ok(ModelGraphBuildSummary {
            model_id: inst.card().model_id.to_string(),
            subnet_count: subnets.len() as u32,
            param_count: params.len() as u32,
            edge_count: edges.len() as u32,
            port_binding_count: bindings.len() as u32,
            role_capabilities_bits: BigInt::from(u64::from(caps.0)),
            param_paths: params
                .iter()
                .map(|p| p.canonical_path.to_string())
                .collect(),
        })
    }
}

#[napi]
pub struct NativeKvCachePrecisionSpec {
    inner: KvCachePrecisionSpec,
}

#[napi]
impl NativeKvCachePrecisionSpec {
    #[napi(constructor)]
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        k_dtype: String,
        v_dtype: String,
        scale_dtype: Option<String>,
        descale_granularity: Option<String>,
        k_scaling: Option<String>,
        v_scaling: Option<String>,
        allow_fp8_qk_gemm: Option<bool>,
        force_fp32_softmax_lse: Option<bool>,
        quant_group_size: Option<u32>,
    ) -> Result<Self> {
        let dg = match descale_granularity
            .as_deref()
            .unwrap_or("per_head")
            .to_ascii_lowercase()
            .as_str()
        {
            "none" => AttnDescaleGranularity::None,
            "per_tensor" => AttnDescaleGranularity::PerTensor,
            "per_layer" => AttnDescaleGranularity::PerLayer,
            "per_head" => AttnDescaleGranularity::PerHead,
            "per_token" => AttnDescaleGranularity::PerToken,
            "per_page" => AttnDescaleGranularity::PerPage,
            "per_head_and_page" => AttnDescaleGranularity::PerHeadAndPage,
            other => {
                return Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown AttnDescaleGranularity '{other}'"),
                ))
            }
        };
        let parse_scaling = |s: &str| -> Result<ScalingType> {
            match s.to_ascii_lowercase().as_str() {
                "none" => Ok(ScalingType::None),
                "per_tensor" => Ok(ScalingType::PerTensor),
                "per_channel" => Ok(ScalingType::PerChannel),
                "block1x128" => Ok(ScalingType::Block1x128),
                "ocp_microscaling32" | "mxfp" => Ok(ScalingType::OcpMicroscaling32),
                "nvfp4" | "nvfp4_two_level16" => Ok(ScalingType::Nvfp4TwoLevel16),
                "delayed_amax" => Ok(ScalingType::DelayedAmax),
                other => Err(Error::new(
                    Status::InvalidArg,
                    format!("unknown ScalingType '{other}'"),
                )),
            }
        };
        let k_dt = parse_dtype(&k_dtype)?;
        let v_dt = parse_dtype(&v_dtype)?;
        let s_dt = scale_dtype
            .as_deref()
            .map(parse_dtype)
            .transpose()?
            .unwrap_or(synop_dtype::ScalarDType::F32);
        let inner = KvCachePrecisionSpec {
            k_dtype: k_dt,
            v_dtype: v_dt,
            scale_dtype: s_dt,
            descale_granularity: dg,
            k_scaling: parse_scaling(k_scaling.as_deref().unwrap_or("per_channel"))?,
            v_scaling: parse_scaling(v_scaling.as_deref().unwrap_or("per_channel"))?,
            allow_fp8_qk_gemm: allow_fp8_qk_gemm.unwrap_or(false),
            force_fp32_softmax_lse: force_fp32_softmax_lse.unwrap_or(true),
            quant_group_size: quant_group_size.unwrap_or(128) as u16,
            _pad: [0; 2],
        };
        Ok(Self { inner })
    }

    #[napi]
    pub fn validate(&self) -> Result<bool> {
        self.inner.validate().map_err(model_err)?;
        Ok(true)
    }

    #[napi(getter)]
    pub fn k_dtype(&self) -> String {
        format!("{:?}", self.inner.k_dtype)
    }

    #[napi(getter)]
    pub fn v_dtype(&self) -> String {
        format!("{:?}", self.inner.v_dtype)
    }

    #[napi(getter)]
    pub fn quant_group_size(&self) -> u32 {
        u32::from(self.inner.quant_group_size)
    }
}

#[napi]
pub struct NativeModalitySpanHeader {
    inner: ModalitySpanHeader,
}

#[napi]
impl NativeModalitySpanHeader {
    #[napi(constructor)]
    pub fn new(
        token_offset: u32,
        token_len: u32,
        encoder_role: Option<String>,
        kind: Option<String>,
        flags: Option<u32>,
    ) -> Result<Self> {
        Ok(Self {
            inner: ModalitySpanHeader {
                mm_hash: ModalityHash::NONE,
                token_offset,
                token_len,
                encoder_role: parse_net_role(encoder_role.as_deref().unwrap_or("vision_encoder"))?,
                kind: parse_modality_kind(kind.as_deref().unwrap_or("vision"))?,
                flags: flags.unwrap_or(0) as u8,
                custom_modality_id: 0,
                _pad: [0; 2],
            },
        })
    }

    #[napi(getter)]
    pub fn token_offset(&self) -> u32 {
        self.inner.token_offset
    }

    #[napi(getter)]
    pub fn token_len(&self) -> u32 {
        self.inner.token_len
    }

    #[napi(getter)]
    pub fn kind(&self) -> String {
        format!("{:?}", self.inner.kind)
    }
}

#[napi]
pub struct NativeEncoderProjectorBridge {
    inner: EncoderProjectorBridge,
}

#[napi]
impl NativeEncoderProjectorBridge {
    #[napi(constructor)]
    pub fn new(
        kind: String,
        encoder_role: String,
        target_role: String,
        output_dim: u32,
        projector_role: Option<String>,
        requires_fp32_coords: Option<bool>,
    ) -> Result<Self> {
        let proj = projector_role.as_deref().map(parse_net_role).transpose()?;
        Ok(Self {
            inner: EncoderProjectorBridge {
                kind: parse_modality_kind(&kind)?,
                custom_modality_id: 0,
                encoder_role: parse_net_role(&encoder_role)?,
                projector_role: proj,
                target_role: parse_net_role(&target_role)?,
                output_dim,
                requires_state_slot: None,
                requires_fp32_coords: requires_fp32_coords.unwrap_or(false),
            },
        })
    }

    #[napi(getter)]
    pub fn output_dim(&self) -> u32 {
        self.inner.output_dim
    }

    #[napi(getter)]
    pub fn requires_fp32_coords(&self) -> bool {
        self.inner.requires_fp32_coords
    }

    #[napi(getter)]
    pub fn kind(&self) -> String {
        format!("{:?}", self.inner.kind)
    }
}

#[napi(object)]
pub struct ModelArchitectureTopologyInfo {
    pub subnet_count: u32,
    pub param_count: u32,
    pub edge_count: u32,
    pub port_binding_count: u32,
    pub param_paths: Vec<String>,
}

#[napi]
pub fn model_inspect_architecture_topology(
    arch: &NativeBuiltArchitecture,
) -> ModelArchitectureTopologyInfo {
    let reg = arch.inner.instance.registry();
    ModelArchitectureTopologyInfo {
        subnet_count: reg.subnets().len() as u32,
        param_count: reg.path_registry().params().len() as u32,
        edge_count: reg.edges().len() as u32,
        port_binding_count: reg.port_bindings().len() as u32,
        param_paths: reg
            .path_registry()
            .params()
            .iter()
            .map(|p| p.canonical_path.to_string())
            .collect(),
    }
}

// ============================================================================
// Full 138-Symbol Model Architecture & Runtime Catalog
// ============================================================================

#[napi(object)]
pub struct ModelArchitectureCatalog {
    pub exported_symbol_count: u32,
    pub builtin_recipe_count: u32,
    pub builtin_family_names: Vec<String>,
    pub quant_recipe_presets: Vec<String>,
    pub weight_source_formats: Vec<String>,
    pub gpt2_unicode_vocab_size: u32,
}

/// Live Layer 4 (`synop-model`) architecture/recipe catalog with compile-time witness over all 138 `synop_model` `pub use` symbols.
#[napi]
#[allow(clippy::type_complexity)]
pub fn model_architecture_catalog() -> ModelArchitectureCatalog {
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
    let specs = model_list_builtin_recipe_specs();
    let ws_reg = WeightSourceRegistry::with_builtins();
    let (b2u, _) = rust_gpt2_byte_to_unicode();

    ModelArchitectureCatalog {
        exported_symbol_count: 138,
        builtin_recipe_count: reg.recipe_count() as u32,
        builtin_family_names: specs.into_iter().map(|s| s.family_name).collect(),
        quant_recipe_presets: model_all_quant_recipe_presets(),
        weight_source_formats: ws_reg.registered_formats(),
        gpt2_unicode_vocab_size: b2u.len() as u32,
    }
}
