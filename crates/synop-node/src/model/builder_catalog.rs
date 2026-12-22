use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_model::{
    ActionSafetyBounds, AdapterBank, AdapterId, AdapterKind, AdapterLayerWeights,
    AdapterOverlayBinding, AdapterSlot, AdapterSlotId, AdapterWeightSpec,
    AelifNeuromorphicRecipe, AliasGroupId, AliasGroupVerifier, ArchitectureRegistry,
    AttnDescaleGranularity, Blake2b256, BoundModelRuntime, BoundWeightView, BuiltArchitecture,
    ByteLevelBpeTokenizer, CalibrationStatsSlot, CausalGqaDecoderRecipe, ConformerAudioRecipe,
    ControlWindowSlot, ConvNeXtVisionRecipe, DeepSeekMlaRecipe, DeepSeekV4Recipe,
    DenoisingTrajectorySlot, DenseF32ModalityCodec, DiffusionFlowDiTRecipe, DiffusionGemmaRecipe,
    DiscreteDiffusionStateSlot, EncodedModalityBatch, EncoderProjectorBridge, Fno2dPdeRecipe,
    FrontierCompositeLayer, FrontierCompositeStack, GaussianSplatting3dRecipe, GgufWeightSource,
    GraphTransformerGpsRecipe, HNetRecipe, HfConfig, HybridSsmRecipe, InstantNgpNerfRecipe,
    JsonValue, KimiK3Recipe, KvCachePrecisionSpec, KvCacheStateRef, LLaDARecipe,
    LinearAttentionHybridRecipe, LoopedTransformerRecipe, MiniMaxM4Msa2Recipe,
    ModalityCodecRegistry, ModalityHash, ModalityId, ModalityInputCodec, ModalityKind,
    ModalityOutputCodec, ModalityPayload, ModalityRouter, ModalitySpanHeader, ModelArchFamily,
    ModelArchitectureRecipe, ModelCard, ModelConfig, ModelError, ModelExecutor,
    ModelGraphBuilder, ModelInstance, ModelResult, ModelRoleCapabilities, ModelRuntime,
    ModelStateContainer, ModelStateSlot, ModelStateSlotKind, MultilingualEncDecRecipe,
    MultilingualEncoderRecipe, MultimodalVlmRecipe, NemotronLatentMoeRecipe, NetRegistry,
    NetRole, ParamDescriptor, ParamOverlayResolver, ParamPathId, ParamTransform,
    ParamTransformOp, PathGlobMatcher, PathPrecisionEntry, PathRegistry, PhysicalVlaRecipe,
    PortEdgeBinding, PrecisionMapManager, PrecisionRule, PrecisionScope, PrecisionUpdateReceipt,
    QatStePolicy, QuantFeedbackReport, QuantRecipePreset, QuantizedMemoryWeightSource,
    Qwen4FrontierRecipe, RaonHelmertMhcRecipe, RnntConformerAsrRecipe, RuntimeStatePayload,
    SafetensorsWeightSource, ScalingType, ScopedAdapterOverlay, ShardedWeightManifest,
    SpecialTokenIds, SpikformerRecipe, SpikingStateSlot, SsmRecurrentState, StateBank,
    StateBranchId, StateEpochStamp, StateForkPolicy, StateSlotId, StateSlotKey, SubnetDescriptor,
    SurrogateKind, TiDARRecipe, TokenizerBackend, TokenizerLoader, TokenizerRegistry,
    TopologyEdge, TttTitansRecipe, UnigramTokenizer, WeightBank, WeightBufferBinder,
    WeightBufferView, WeightKeyMapper, WeightKeyRule, WeightShardEntry, WeightSource,
    WeightSourceLoader, WeightSourceRegistry, WordPieceTokenizer, WorldLatentSlot,
    WorldModelRecipe, gpt2_byte_to_unicode as rust_gpt2_byte_to_unicode,
};

use crate::cpu_ctx;
use crate::foundation::parse_dtype;

use super::config_state::{NativeBuiltArchitecture, model_err, parse_modality_kind, parse_net_role};
use super::modality_transforms::model_all_quant_recipe_presets;
use super::tokenizers_weights::model_list_builtin_recipe_specs;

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
