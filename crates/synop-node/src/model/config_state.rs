use std::collections::BTreeMap;
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_compute::DenseTensor;
use synop_model::{
    AdapterBank, AdapterId, AdapterKind, AdapterLayerWeights, AdapterSlot, AliasGroupVerifier,
    ArchitectureRegistry, BoundModelRuntime, BuiltArchitecture, CalibrationStatsSlot,
    ControlWindowSlot, DenoisingTrajectorySlot, DiscreteDiffusionStateSlot, HfConfig,
    ModalityKind, ModelError, ModelExecutor, ModelStateContainer, ModelStateSlot,
    ModelStateSlotKind, NetRegistry, NetRole, ParamPathId, PrecisionMapManager,
    QuantRecipePreset, ScopedAdapterOverlay, SpikingStateSlot, StateBank, StateForkPolicy,
    StateSlotId, StateSlotKey, WeightBank, WeightBufferBinder, WorldLatentSlot,
};
use synop_nn::TensorPacket;

use crate::{NativeTensor, cpu_ctx};

use super::modality_transforms::NativeAdapterLayerWeights;

pub(super) fn model_err(e: ModelError) -> Error {
    match e {
        ModelError::InvalidArgument(_)
        | ModelError::InvalidArgumentDetail(_)
        | ModelError::Fp32CoordPinViolation { .. } => Error::new(Status::InvalidArg, format!("{e:?}")),
        _ => Error::new(Status::GenericFailure, format!("{e:?}")),
    }
}

pub(super) fn parse_net_role(name: &str) -> Result<NetRole> {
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

pub(super) fn parse_modality_kind(name: &str) -> Result<ModalityKind> {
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
    pub(super) inner: BuiltArchitecture,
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
