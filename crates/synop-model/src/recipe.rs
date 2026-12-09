//! Phase 3 Universal HuggingFace Architecture Loader (`HfConfig`, `WeightKeyMapper`,
//! dyn-compatible `ModelArchitectureRecipe` SPI, and `ArchitectureRegistry` with 9 built-in
//! architecture family recipes covering 35+ HF `model_type`s across Language, Multilingual,
//! Multimodal/VLM, Diffusion/Flow, World Models, Physical AI / VLA Robotics, and SSM/Hybrid).

use std::collections::BTreeMap;
use std::sync::Arc;

use synop_3d::{GaussianSplat3dScene, InstantNgpNerfModel};
use synop_audio::{ConformerBlock, RnntTransducerModel};
use synop_compute::{AelifParams, ComputeContext, HashGridConfig};
use synop_dtype::{PhiloxKey, RngDomain};
use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, AelifSpikingBlock, AffinityKind, AttentionMaskMode,
    AttentionResidualConnection, ConditionedDiTBlock, ConditionedDiTConfig,
    ContinuousActionHead, EngramConfig, EngramMemoryBlock, Fno2dBlock,
    GatedResidualConnection, GraphTransformerGpsBlock, HNetBlock, HNetConfig,
    HybridSequenceBlock, InputInjectionMode, Linear, LinearAttention,
    LinearAttentionConfig, LinearAttentionVariant, LoopedTransformerBlock, LoopedTransformerConfig,
    LutTokenCanonicalizer, ManifoldHyperConnection, MemoryTableResidency, MoeBalancePolicy,
    MoeDispatchPolicy, Module, NoopParamOverlay, ParamOverlay, PortModule, PositionEncodingKind,
    ResidualConnection, ResidualStreamState, RoutingSelection, SequenceMixer,
    SparseAttentionBlock, SparseAttentionConfig, SparseAttentionVariant, SpikformerBlock,
    SpikformerConfig, SplitMix64, SsmBlock, StandardResidual, TensorPacket, TttLinearBlock,
    UniversalAttention, UniversalAttentionConfig, UniversalMoeBlock, UniversalMoeConfig,
    PORT_LOOKAHEAD_HIDDEN,
};
use synop_vision::ConvNeXtBlock;

use crate::json::JsonValue;
use crate::topology::{
    ModelArchFamily, ModelConfig, ModelError, ModelGraphBuilder, ModelInstance, ModelResult,
    ModelRoleCapabilities, NetRole,
};

// ============================================================================
// Parsed HuggingFace config.json
// ============================================================================

/// Parsed HuggingFace `config.json` with canonical fields and full raw [`JsonValue`] access
/// for family-specific sub-configs (`vision_config`, `text_config`, `action_config`, etc.).
#[derive(Debug, Clone)]
pub struct HfConfig {
    pub model_type: String,
    pub architectures: Vec<String>,
    pub vocab_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_hidden_layers: usize,
    pub num_attention_heads: usize,
    pub num_key_value_heads: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    pub raw: JsonValue,
}

impl HfConfig {
    /// Parses a HuggingFace `config.json` string using SynOP's zero-crate RFC 8259 JSON parser.
    pub fn from_json_str(json: &str) -> ModelResult<Self> {
        let raw = JsonValue::parse(json)?;
        Self::from_json_value(raw)
    }

    pub fn from_json_value(raw: JsonValue) -> ModelResult<Self> {
        let text_sub = raw.get("text_config");
        let get_u = |k: &str| -> Option<usize> {
            raw.get_usize(k)
                .or_else(|| text_sub.and_then(|t| t.get_usize(k)))
        };
        let get_f = |k: &str| -> Option<f32> {
            raw.get_f32(k)
                .or_else(|| text_sub.and_then(|t| t.get_f32(k)))
        };

        let model_type = raw
            .get_str("model_type")
            .unwrap_or("custom")
            .to_ascii_lowercase();
        let architectures = raw
            .get_array("architectures")
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(ToString::to_string))
                    .collect()
            })
            .unwrap_or_default();

        let hidden_size = get_u("hidden_size")
            .or_else(|| get_u("d_model"))
            .or_else(|| get_u("n_embd"))
            .unwrap_or(64);
        let num_attention_heads = get_u("num_attention_heads")
            .or_else(|| get_u("num_heads"))
            .or_else(|| get_u("n_head"))
            .unwrap_or(4)
            .max(1);
        let num_key_value_heads = get_u("num_key_value_heads")
            .or_else(|| get_u("num_kv_heads"))
            .unwrap_or(num_attention_heads)
            .max(1);
        let intermediate_size = get_u("intermediate_size")
            .or_else(|| get_u("d_ff"))
            .unwrap_or(hidden_size * 4);
        let num_hidden_layers = get_u("num_hidden_layers")
            .or_else(|| get_u("num_layers"))
            .or_else(|| get_u("n_layer"))
            .unwrap_or(1)
            .max(1);
        let vocab_size = get_u("vocab_size").unwrap_or(1024);
        let rope_theta = get_f("rope_theta").unwrap_or(10_000.0);
        let rms_norm_eps = get_f("rms_norm_eps")
            .or_else(|| get_f("layer_norm_eps"))
            .unwrap_or(1e-6);

        Ok(Self {
            model_type,
            architectures,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            rope_theta,
            rms_norm_eps,
            raw,
        })
    }

    pub fn to_synop_model_config(
        &self,
        arch_family: ModelArchFamily,
        capabilities: ModelRoleCapabilities,
    ) -> ModelConfig {
        let mut cfg = ModelConfig::simple_decoder(
            self.vocab_size as u32,
            self.hidden_size as u32,
            self.num_hidden_layers as u32,
            self.num_attention_heads as u32,
        );
        cfg.intermediate_size = self.intermediate_size as u32;
        cfg.num_key_value_heads = self.num_key_value_heads as u32;
        cfg.arch_family = arch_family;
        cfg.capabilities = capabilities;
        cfg
    }
}

// ============================================================================
// WeightKeyMapper (HF safetensors <-> SynOP canonical parameter paths)
// ============================================================================

/// Single bidirectional mapping rule between HuggingFace checkpoint tensor names and
/// SynOP canonical `ModelInstance` parameter paths (`<role>.<module_path>`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum WeightKeyRule {
    Exact {
        hf_key: String,
        synop_key: String,
    },
    PrefixReplace {
        hf_prefix: String,
        synop_prefix: String,
    },
}

/// Translates HuggingFace `safetensors` / checkpoint parameter names into SynOP canonical
/// `PathRegistry` paths (and vice versa) without requiring regex dependencies.
#[derive(Debug, Clone, Default)]
pub struct WeightKeyMapper {
    rules: Vec<WeightKeyRule>,
}

impl WeightKeyMapper {
    pub fn new() -> Self {
        Self { rules: Vec::new() }
    }

    pub fn add_exact(&mut self, hf_key: impl Into<String>, synop_key: impl Into<String>) {
        self.rules.push(WeightKeyRule::Exact {
            hf_key: hf_key.into(),
            synop_key: synop_key.into(),
        });
    }

    pub fn add_prefix(&mut self, hf_prefix: impl Into<String>, synop_prefix: impl Into<String>) {
        self.rules.push(WeightKeyRule::PrefixReplace {
            hf_prefix: hf_prefix.into(),
            synop_prefix: synop_prefix.into(),
        });
    }

    pub fn rules(&self) -> &[WeightKeyRule] {
        &self.rules
    }

    /// Maps a HuggingFace tensor key to its SynOP canonical parameter path.
    pub fn map_hf_to_synop(&self, hf_key: &str) -> Option<String> {
        for r in &self.rules {
            match r {
                WeightKeyRule::Exact {
                    hf_key: h,
                    synop_key: s,
                } if h == hf_key => return Some(s.clone()),
                WeightKeyRule::PrefixReplace {
                    hf_prefix,
                    synop_prefix,
                } => {
                    if let Some(rest) = hf_key.strip_prefix(hf_prefix.as_str()) {
                        return Some(format!("{synop_prefix}{rest}"));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Reverse-maps a SynOP canonical parameter path back to its HuggingFace checkpoint key.
    pub fn map_synop_to_hf(&self, synop_key: &str) -> Option<String> {
        for r in &self.rules {
            match r {
                WeightKeyRule::Exact {
                    hf_key: h,
                    synop_key: s,
                } if s == synop_key => return Some(h.clone()),
                WeightKeyRule::PrefixReplace {
                    hf_prefix,
                    synop_prefix,
                } => {
                    if let Some(rest) = synop_key.strip_prefix(synop_prefix.as_str()) {
                        return Some(format!("{hf_prefix}{rest}"));
                    }
                }
                _ => {}
            }
        }
        None
    }

    /// Batch-remaps a list of HF tensor names -> `(synop_path, hf_key)` map.
    pub fn remap_hf_keys(&self, hf_keys: &[&str]) -> BTreeMap<String, String> {
        let mut out = BTreeMap::new();
        for &k in hf_keys {
            if let Some(sk) = self.map_hf_to_synop(k) {
                out.insert(sk, k.to_string());
            }
        }
        out
    }
}

// ============================================================================
// Open ModelArchitectureRecipe SPI (0 E0191) & ArchitectureRegistry
// ============================================================================

/// Result of instantiating a HuggingFace architecture via [`ModelArchitectureRecipe::build`].
pub struct BuiltArchitecture {
    pub instance: ModelInstance,
    pub key_mapper: WeightKeyMapper,
    pub family_name: &'static str,
    pub model_type: String,
}

/// Dyn-compatible (`0 E0191`) Open Architecture Recipe SPI.
/// Any external HuggingFace architecture family, proprietary world simulator, or custom robotics
/// policy can implement this trait and register into [`ArchitectureRegistry`] without modifying
/// core SynOP crates.
pub trait ModelArchitectureRecipe: Send + Sync {
    fn family_name(&self) -> &'static str;
    fn supported_model_types(&self) -> &[&'static str];

    fn supports(&self, cfg: &HfConfig) -> bool {
        self.supported_model_types()
            .iter()
            .any(|&t| t.eq_ignore_ascii_case(&cfg.model_type))
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture>;
}

const _: Option<&dyn ModelArchitectureRecipe> = None;

/// Registry of built-in and user-registered [`ModelArchitectureRecipe`]s.
pub struct ArchitectureRegistry {
    recipes: Vec<Arc<dyn ModelArchitectureRecipe>>,
}

impl Default for ArchitectureRegistry {
    fn default() -> Self {
        Self::with_builtin_recipes()
    }
}

impl ArchitectureRegistry {
    pub fn empty() -> Self {
        Self {
            recipes: Vec::new(),
        }
    }

    /// Creates a registry preloaded with all 12 built-in universal HF architecture recipes
    /// spanning 52+ `model_type`s across Language, Multilingual, Linear Attention (KDA/GDN/GDN-2/GLA/DeltaNet/SSD),
    /// Looped Transformers (Inkling Mini/Ouro/Huginn), H-Net Dynamic Chunking, Multimodal/VLM,
    /// Diffusion/Flow, World Models, Physical AI / VLA Robotics, and SSM/Hybrid.
    pub fn with_builtin_recipes() -> Self {
        let mut reg = Self::empty();
        reg.register(Arc::new(CausalGqaDecoderRecipe));
        reg.register(Arc::new(DeepSeekMlaRecipe));
        reg.register(Arc::new(LinearAttentionHybridRecipe));
        reg.register(Arc::new(LoopedTransformerRecipe));
        reg.register(Arc::new(HNetRecipe));
        reg.register(Arc::new(MultilingualEncoderRecipe));
        reg.register(Arc::new(MultilingualEncDecRecipe));
        reg.register(Arc::new(MultimodalVlmRecipe));
        reg.register(Arc::new(DiffusionFlowDiTRecipe));
        reg.register(Arc::new(WorldModelRecipe));
        reg.register(Arc::new(PhysicalVlaRecipe));
        reg.register(Arc::new(HybridSsmRecipe));
        // 2026 Frontier 5-Pillar Architecture Recipes (13-18)
        reg.register(Arc::new(DeepSeekV4Recipe));
        reg.register(Arc::new(MiniMaxM4Msa2Recipe));
        reg.register(Arc::new(Qwen4FrontierRecipe));
        reg.register(Arc::new(KimiK3Recipe));
        reg.register(Arc::new(RaonHelmertMhcRecipe));
        reg.register(Arc::new(NemotronLatentMoeRecipe));
        // Discrete Diffusion Language Model (DLM) Frontier Recipes (19-21)
        reg.register(Arc::new(LLaDARecipe));
        reg.register(Arc::new(TiDARRecipe));
        reg.register(Arc::new(DiffusionGemmaRecipe));
        // Special-Domain Recipes (22-26: SNN, GNN/GPS, 2D FNO, Audio Conformer, TTT/Titans)
        reg.register(Arc::new(SpikformerRecipe));
        reg.register(Arc::new(GraphTransformerGpsRecipe));
        reg.register(Arc::new(Fno2dPdeRecipe));
        reg.register(Arc::new(ConformerAudioRecipe));
        reg.register(Arc::new(TttTitansRecipe));
        // Vision/timm, RNN-T ASR, 3DGS, Instant-NGP NeRF & AELIF Recipes (27-31)
        reg.register(Arc::new(ConvNeXtVisionRecipe));
        reg.register(Arc::new(RnntConformerAsrRecipe));
        reg.register(Arc::new(GaussianSplatting3dRecipe));
        reg.register(Arc::new(InstantNgpNerfRecipe));
        reg.register(Arc::new(AelifNeuromorphicRecipe));
        reg
    }

    /// Registers a new recipe with highest priority (so user overrides take precedence over builtins).
    pub fn register(&mut self, recipe: Arc<dyn ModelArchitectureRecipe>) {
        self.recipes.insert(0, recipe);
    }

    pub fn recipe_count(&self) -> usize {
        self.recipes.len()
    }

    pub fn find_for(&self, cfg: &HfConfig) -> Option<&Arc<dyn ModelArchitectureRecipe>> {
        self.recipes.iter().find(|r| r.supports(cfg))
    }

    /// Parses HF `config.json`, selects the matching recipe, and builds a live runnable
    /// [`ModelInstance`] + [`WeightKeyMapper`].
    pub fn build_from_json(
        &self,
        ctx: &ComputeContext,
        config_json: &str,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let cfg = HfConfig::from_json_str(config_json)?;
        self.build_from_config(ctx, &cfg, seed)
    }

    pub fn build_from_config(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let recipe = self.find_for(cfg).ok_or_else(|| {
            ModelError::InvalidArgumentDetail(format!(
                "No ModelArchitectureRecipe registered for model_type='{}'",
                cfg.model_type
            ))
        })?;
        recipe.build(ctx, cfg, seed)
    }
}

// ============================================================================
// 9 Built-in Universal HuggingFace Architecture Recipes
// ============================================================================

/// 1. Causal GQA Decoder Recipe (`llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`,
/// `yi`, `phi3`, `internlm2`, `cohere`).
pub struct CausalGqaDecoderRecipe;

impl ModelArchitectureRecipe for CausalGqaDecoderRecipe {
    fn family_name(&self) -> &'static str {
        "causal_gqa_decoder"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "yi", "phi3",
            "internlm2", "cohere",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rope_theta,
        );
        // Auto-detect model-family nuances from HF config.json
        if matches!(cfg.model_type.as_str(), "qwen3" | "gemma3")
            || cfg.raw.get_bool("qk_norm").unwrap_or(false)
        {
            attn_cfg.qk_norm = true;
            attn_cfg.qk_norm_eps = cfg.rms_norm_eps;
        }
        if let Some(cap) = cfg.raw.get_f32("attn_logit_softcapping") {
            attn_cfg.logit_softcap = Some(cap);
        }
        if let Some(sw) = cfg.raw.get_usize("sliding_window") {
            if sw > 0 {
                attn_cfg.mask_mode = AttentionMaskMode::SlidingWindow { window_size: sw };
            }
        }

        let backbone: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::DecoderOnlyLlm,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, backbone)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.layers.0.self_attn.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 2. DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) Recipe.
pub struct DeepSeekMlaRecipe;

impl ModelArchitectureRecipe for DeepSeekMlaRecipe {
    fn family_name(&self) -> &'static str {
        "deepseek_mla"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["deepseek_v2", "deepseek_v3", "deepseek_r1"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let q_lora_rank = cfg.raw.get_usize("q_lora_rank").unwrap_or(cfg.hidden_size / 2).max(2);
        let kv_lora_rank = cfg.raw.get_usize("kv_lora_rank").unwrap_or(cfg.hidden_size / 2).max(2);
        let head_dim = (cfg.hidden_size / cfg.num_attention_heads).max(2);
        let qk_head_dim = cfg
            .raw
            .get_usize("qk_nope_head_dim")
            .map(|n| n + cfg.raw.get_usize("qk_rope_head_dim").unwrap_or(0))
            .unwrap_or(head_dim);
        let v_head_dim = cfg.raw.get_usize("v_head_dim").unwrap_or(head_dim);

        let backbone: Arc<dyn PortModule> = Arc::new(UniversalAttention::new_mla(
            ctx,
            cfg.hidden_size,
            cfg.num_attention_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_head_dim,
            v_head_dim,
            AttentionMaskMode::Causal,
            PositionEncodingKind::Rope {
                theta: cfg.rope_theta,
                pos_offset: 0,
            },
            &mut rng,
        )?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::MixtureOfExperts,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, backbone)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.layers.0.self_attn.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 3. Multilingual Bidirectional Encoder Recipe (`bert`, `xlm-roberta`, `roberta`, `deberta-v2`,
/// `camembert`, `albert`, `bge`, `e5`).
pub struct MultilingualEncoderRecipe;

impl ModelArchitectureRecipe for MultilingualEncoderRecipe {
    fn family_name(&self) -> &'static str {
        "multilingual_encoder"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "bert",
            "xlm-roberta",
            "roberta",
            "deberta-v2",
            "camembert",
            "albert",
            "bge",
            "e5",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let enc_cfg =
            UniversalAttentionConfig::bidirectional(cfg.hidden_size, cfg.num_attention_heads, false);
        let encoder: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &enc_cfg, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::EmbeddingReranker,
            ModelRoleCapabilities::ENCODER_ONLY
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::TEXT_ENCODER, encoder)?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_exact("encoder.layer.0.attention.self.query.weight", "text_encoder::q_proj.weight");
        km.add_exact("encoder.layer.0.attention.self.key.weight", "text_encoder::k_proj.weight");
        km.add_exact("encoder.layer.0.attention.self.value.weight", "text_encoder::v_proj.weight");
        km.add_exact("encoder.layer.0.attention.output.dense.weight", "text_encoder::o_proj.weight");
        km.add_prefix("encoder.layer.0.attention.", "text_encoder::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 4. Multilingual Encoder-Decoder Recipe (`t5`, `mt5`, `mbart`, `bart`, `whisper`, `nllb`, `m2m_100`).
pub struct MultilingualEncDecRecipe;

impl ModelArchitectureRecipe for MultilingualEncDecRecipe {
    fn family_name(&self) -> &'static str {
        "multilingual_encoder_decoder"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["t5", "mt5", "mbart", "bart", "whisper", "nllb", "m2m_100"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let enc_cfg =
            UniversalAttentionConfig::bidirectional(cfg.hidden_size, cfg.num_attention_heads, false);
        let dec_cfg = UniversalAttentionConfig::cross_attention(
            cfg.hidden_size,
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        );
        let encoder: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &enc_cfg, &mut rng)?);
        let decoder: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &dec_cfg, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let arch_fam = if cfg.model_type == "whisper" {
            ModelArchFamily::AudioSpeech
        } else {
            ModelArchFamily::EncoderDecoder
        };
        let mut caps = ModelRoleCapabilities::ENCODER_DECODER
            .union(ModelRoleCapabilities::CAUSAL_LM)
            .union(ModelRoleCapabilities::MULTILINGUAL)
            .union(ModelRoleCapabilities::MULTI_LORA);
        if cfg.model_type == "whisper" {
            caps = caps.union(ModelRoleCapabilities::AUDIO_INPUT);
        }

        let instance = ModelGraphBuilder::new(cfg.to_synop_model_config(arch_fam, caps), ctx.device().handle())?
            .add_port_subnet(NetRole::TEXT_ENCODER, encoder)?
            .add_port_subnet(NetRole::CROSS_ATTN_DECODER, decoder)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::TEXT_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::CROSS_ATTN_DECODER,
                TensorPacket::PORT_ENCODER_KV,
            )?
            .connect_ports(
                NetRole::CROSS_ATTN_DECODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_exact("encoder.block.0.layer.0.SelfAttention.q.weight", "text_encoder::q_proj.weight");
        km.add_exact("encoder.block.0.layer.0.SelfAttention.k.weight", "text_encoder::k_proj.weight");
        km.add_exact("encoder.block.0.layer.0.SelfAttention.v.weight", "text_encoder::v_proj.weight");
        km.add_exact("encoder.block.0.layer.0.SelfAttention.o.weight", "text_encoder::o_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.q.weight", "cross_attn_decoder::q_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.k.weight", "cross_attn_decoder::k_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.v.weight", "cross_attn_decoder::v_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.o.weight", "cross_attn_decoder::o_proj.weight");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 5. Multimodal Vision-Language (VLM) Recipe (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `llava`,
/// `internvl`, `paligemma`, `idefics3`) with 3D M-RoPE backbone!
pub struct MultimodalVlmRecipe;

impl ModelArchitectureRecipe for MultimodalVlmRecipe {
    fn family_name(&self) -> &'static str {
        "multimodal_vlm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_vl",
            "llava",
            "internvl",
            "paligemma",
            "idefics3",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let vis_dim = cfg
            .raw
            .get("vision_config")
            .and_then(|v| v.get_usize("hidden_size"))
            .unwrap_or(cfg.hidden_size);
        let vis_heads = cfg
            .raw
            .get("vision_config")
            .and_then(|v| v.get_usize("num_heads").or_else(|| v.get_usize("num_attention_heads")))
            .unwrap_or(cfg.num_attention_heads)
            .max(1);

        let vis_cfg = UniversalAttentionConfig::bidirectional(vis_dim, vis_heads, false);
        let vis_enc: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &vis_cfg, &mut rng)?);
        let projector = Arc::new(Linear::new_with_bias(ctx, vis_dim, cfg.hidden_size, &mut rng)?);

        // Configure 3D M-RoPE if head_dim is divisible by 2 and >= 6 (else standard 1D RoPE)
        let mut lm_cfg = UniversalAttentionConfig::causal_gqa(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rope_theta,
        );
        let hd = lm_cfg.head_dim;
        if hd >= 6 && hd % 2 == 0 {
            let a0 = ((hd / 3) / 2).max(1) * 2;
            let a1 = ((hd / 3) / 2).max(1) * 2;
            let a2 = hd - a0 - a1;
            if a2 >= 2 && a2 % 2 == 0 {
                lm_cfg.pos_encoding = PositionEncodingKind::MultiAxisRope {
                    theta: cfg.rope_theta,
                    axis_dims: [a0, a1, a2],
                };
            }
        }
        let backbone: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &lm_cfg, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::MultimodalVlm,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::VISION_ENCODER, vis_enc)?
            .add_unary_subnet(NetRole::PROJECTOR, projector)?
            .add_port_subnet(NetRole::BACKBONE, backbone)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::PROJECTOR,
                TensorPacket::PORT_INPUT,
            )?
            .connect_ports(
                NetRole::PROJECTOR,
                TensorPacket::PORT_OUTPUT,
                NetRole::BACKBONE,
                TensorPacket::PORT_HIDDEN,
            )?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("visual.blocks.0.attn.", "vision_encoder::");
        km.add_prefix("visual.merger.mlp.0.", "projector::");
        km.add_prefix("multi_modal_projector.linear_1.", "projector::");
        km.add_prefix("model.layers.0.self_attn.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 6. Diffusion / Rectified Flow DiT Recipe (`dit`, `flux`, `sd3`, `sd3_5`, `wan`, `cogvideox`,
/// `pixart`, `hunyuan_video`).
pub struct DiffusionFlowDiTRecipe;

impl ModelArchitectureRecipe for DiffusionFlowDiTRecipe {
    fn family_name(&self) -> &'static str {
        "diffusion_flow_dit"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "dit",
            "flux",
            "sd3",
            "sd3_5",
            "wan",
            "cogvideox",
            "pixart",
            "hunyuan_video",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_cond = cfg.raw.get_usize("pooled_projection_dim").unwrap_or(cfg.hidden_size);
        let text_dim = cfg.raw.get_usize("joint_attention_dim").unwrap_or(cfg.hidden_size);

        let text_enc_cfg =
            UniversalAttentionConfig::bidirectional(text_dim, cfg.num_attention_heads, false);
        let text_enc: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &text_enc_cfg, &mut rng)?);

        let mut dit_cfg = ConditionedDiTConfig::standard(
            cfg.hidden_size,
            d_cond,
            cfg.num_attention_heads,
            cfg.intermediate_size,
        );
        dit_cfg.cross_attn_kv_dim = Some(text_dim);
        dit_cfg.norm_eps = cfg.rms_norm_eps;
        let dit_block: Arc<dyn PortModule> =
            Arc::new(ConditionedDiTBlock::new(ctx, &dit_cfg, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::DiffusionFlow,
            ModelRoleCapabilities::DIFFUSION_FLOW
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::TEXT_ENCODER, text_enc)?
            .add_port_subnet(NetRole::FLOW_VELOCITY_NET, dit_block)?
            .connect_ports(
                NetRole::TEXT_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::FLOW_VELOCITY_NET,
                TensorPacket::PORT_ENCODER_KV,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("text_encoder.layers.0.self_attn.", "text_encoder::");
        km.add_prefix("transformer_blocks.0.", "flow_velocity_net::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 7. Action-Conditioned World Model Recipe (`cosmos_world`, `genie`, `vjepa2_ac`, `diamond`,
/// `dreamer_v3`, `oasis`).
pub struct WorldModelRecipe;

impl ModelArchitectureRecipe for WorldModelRecipe {
    fn family_name(&self) -> &'static str {
        "world_model_dynamics"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "cosmos_world",
            "genie",
            "vjepa2_ac",
            "diamond",
            "dreamer_v3",
            "oasis",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_action = cfg.raw.get_usize("action_dim").unwrap_or(6);
        let with_reward = cfg.raw.get_bool("with_reward_head").unwrap_or(true);

        let vis_enc = Arc::new(Linear::new_with_bias(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            &mut rng,
        )?);
        let dyn_cfg = ActionConditionedDynamicsConfig {
            d_latent: cfg.hidden_size,
            d_action,
            d_cond: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            d_ff: cfg.intermediate_size,
            with_reward_head: with_reward,
            norm_eps: cfg.rms_norm_eps,
        };
        let dynamics: Arc<dyn PortModule> =
            Arc::new(ActionConditionedDynamics::new(ctx, &dyn_cfg, &mut rng)?);
        let world_dec = Arc::new(Linear::new_with_bias(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            &mut rng,
        )?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::WorldModel,
            ModelRoleCapabilities::WORLD_ROLLOUT
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::DIFFUSION_FLOW)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_unary_subnet(NetRole::VISION_ENCODER, vis_enc)?
            .add_port_subnet(NetRole::DYNAMICS_MODEL, dynamics)?
            .add_unary_subnet(NetRole::WORLD_DECODER, world_dec)?
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_LATENT,
            )?
            .connect_ports(
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_LATENT,
                NetRole::WORLD_DECODER,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("world_encoder.", "vision_encoder::");
        km.add_prefix("dynamics.", "dynamics_model::");
        km.add_prefix("world_decoder.", "world_decoder::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 8. Physical AI / VLA Robotics Policy Recipe (`pi0`, `openvla`, `act`, `groot`, `octo`,
/// `smolvla`, `lerobot_diffusion`) with automatic `GATE-07` FP32 pinning & `ActionSafetyConfig`!
pub struct PhysicalVlaRecipe;

impl ModelArchitectureRecipe for PhysicalVlaRecipe {
    fn family_name(&self) -> &'static str {
        "physical_vla_policy"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "pi0",
            "openvla",
            "act",
            "groot",
            "octo",
            "smolvla",
            "lerobot_diffusion",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let proprio_dim = cfg.raw.get_usize("proprio_dim").unwrap_or(7);
        let action_dim = cfg.raw.get_usize("action_dim").unwrap_or(7);
        let horizon = cfg
            .raw
            .get_usize("chunk_size")
            .or_else(|| cfg.raw.get_usize("action_horizon"))
            .unwrap_or(8);
        let action_limit = cfg.raw.get_f32("action_bound").unwrap_or(1.0);
        let max_delta = cfg.raw.get_f32("max_delta_per_step");
        let mode = match cfg.model_type.as_str() {
            "pi0" | "groot" | "lerobot_diffusion" => ActionHeadMode::FlowVelocity,
            _ => ActionHeadMode::DirectRegression,
        };

        let vis_enc = Arc::new(Linear::new_with_bias(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            &mut rng,
        )?);
        let proprio_enc = Arc::new(Linear::new_with_bias(
            ctx,
            proprio_dim,
            cfg.hidden_size,
            &mut rng,
        )?);
        let safety = ActionSafetyConfig::symmetric(action_dim, action_limit, max_delta)?;
        let action_head: Arc<dyn PortModule> = Arc::new(ContinuousActionHead::new(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            horizon,
            action_dim,
            mode,
            safety,
            &mut rng,
        )?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::PhysicalVlaPolicy,
            ModelRoleCapabilities::PHYSICAL_CONTROL
                .union(ModelRoleCapabilities::ACTION_CHUNKING)
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_unary_subnet(NetRole::VISION_ENCODER, vis_enc)?
            // PROPRIO_ENCODER & ACTION_HEAD automatically receive GATE-07 FP32 coord pinning in ModelGraphBuilder!
            .add_unary_subnet(NetRole::PROPRIO_ENCODER, proprio_enc)?
            .add_port_subnet(NetRole::ACTION_HEAD, action_head)?
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::ACTION_HEAD,
                TensorPacket::PORT_COND,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("vision_backbone.", "vision_encoder::");
        km.add_prefix("proprio_proj.", "proprio_encoder::");
        km.add_prefix("action_head.", "action_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 9. Hybrid State-Space Model (SSM) Recipe (`mamba`, `mamba2`, `jamba`, `zamba`, `rwkv6`).
pub struct HybridSsmRecipe;

impl ModelArchitectureRecipe for HybridSsmRecipe {
    fn family_name(&self) -> &'static str {
        "hybrid_ssm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["mamba", "mamba2", "jamba", "zamba", "rwkv6"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_state = cfg
            .raw
            .get_usize("state_size")
            .or_else(|| cfg.raw.get_usize("d_state"))
            .unwrap_or(16);
        let ssm = Arc::new(SsmBlock::new(ctx, cfg.hidden_size, d_state, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::SSM_STATEFUL)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_unary_subnet(NetRole::BACKBONE, ssm)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("backbone.layers.0.mixer.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 10. Unified Linear Attention & Hybrid Attention-SSM Equivalence Recipe
/// (`linear_attention`, `kda`, `kimi_linear`, `gdn`, `gdn2`, `qwen3_next`, `deltanet`, `gla`, `retnet`, `rwkv7`).
/// Instantiates [`HybridSequenceBlock`] holding a class-equivalent `Arc<dyn SequenceMixer>`
/// ([`LinearAttention`] backed by Layer 1 CPU + fused CUDA NVRTC `linear_attention_recurrence`!).
pub struct LinearAttentionHybridRecipe;

impl ModelArchitectureRecipe for LinearAttentionHybridRecipe {
    fn family_name(&self) -> &'static str {
        "linear_attention"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "linear_attention",
            "kda",
            "kimi_linear",
            "gdn",
            "gdn2",
            "qwen3_next",
            "deltanet",
            "gla",
            "retnet",
            "rwkv7",
            "mamba2_ssd",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let variant = match cfg.model_type.as_str() {
            "kda" | "kimi_linear" => LinearAttentionVariant::Kda,
            "gdn" | "qwen3_next" => LinearAttentionVariant::Gdn,
            "gdn2" | "rwkv7" => LinearAttentionVariant::Gdn2,
            "deltanet" => LinearAttentionVariant::DeltaNet,
            "gla" => LinearAttentionVariant::Gla,
            "retnet" => LinearAttentionVariant::RetNet,
            "mamba2_ssd" => LinearAttentionVariant::Mamba2Ssd,
            _ => match cfg.raw.get_str("linear_attn_variant").unwrap_or("gdn") {
                "kda" => LinearAttentionVariant::Kda,
                "gdn2" => LinearAttentionVariant::Gdn2,
                "deltanet" => LinearAttentionVariant::DeltaNet,
                "gla" => LinearAttentionVariant::Gla,
                "retnet" => LinearAttentionVariant::RetNet,
                "mamba2_ssd" => LinearAttentionVariant::Mamba2Ssd,
                "standard" => LinearAttentionVariant::StandardLinear,
                _ => LinearAttentionVariant::Gdn,
            },
        };
        let mut la_cfg =
            LinearAttentionConfig::for_variant(variant, cfg.hidden_size, cfg.num_attention_heads);
        la_cfg.norm_eps = cfg.rms_norm_eps;
        if let Some(dk) = cfg.raw.get_usize("head_k_dim") {
            la_cfg.head_k_dim = dk;
        }
        if let Some(dv) = cfg.raw.get_usize("head_v_dim") {
            la_cfg.head_v_dim = dv;
        }

        let mixer: Arc<dyn SequenceMixer> = Arc::new(LinearAttention::new(ctx, &la_cfg, &mut rng)?);
        let block: Arc<dyn PortModule> = Arc::new(HybridSequenceBlock::new(
            ctx,
            mixer,
            cfg.intermediate_size,
            cfg.rms_norm_eps,
            &mut rng,
        )?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::SSM_STATEFUL)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, block)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.layers.0.linear_attn.", "backbone::mixer.");
        km.add_prefix("model.layers.0.self_attn.", "backbone::mixer.");
        km.add_prefix("model.layers.0.mlp.", "backbone::mlp.");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 11. Looped Transformer Recipe (`inkling_mini`, `ouro`, `huginn`, `looped_transformer`)
/// with weight-tied recurrent depth, input anchoring, sinusoidal step embedding, and ACT early-exit!
pub struct LoopedTransformerRecipe;

impl ModelArchitectureRecipe for LoopedTransformerRecipe {
    fn family_name(&self) -> &'static str {
        "looped_transformer"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["inkling_mini", "ouro", "huginn", "looped_transformer"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let max_loops = cfg
            .raw
            .get_usize("num_loops")
            .or_else(|| cfg.raw.get_usize("max_loops"))
            .unwrap_or(6);
        let min_loops = cfg.raw.get_usize("min_loops").unwrap_or(1).min(max_loops);
        let halting_threshold = cfg.raw.get_f32("halting_threshold");
        let injection = match cfg.model_type.as_str() {
            "huginn" | "ouro" => InputInjectionMode::Gated,
            _ => InputInjectionMode::Additive,
        };

        let attn_cfg = UniversalAttentionConfig::causal_gqa(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rope_theta,
        );
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
        let loop_cfg = LoopedTransformerConfig {
            d_model: cfg.hidden_size,
            d_ff: cfg.intermediate_size,
            min_loops,
            max_loops,
            input_injection: injection,
            use_step_embedding: true,
            halting_threshold,
            norm_eps: cfg.rms_norm_eps,
        };
        let core: Arc<dyn PortModule> =
            Arc::new(LoopedTransformerBlock::new(ctx, loop_cfg, vec![mixer], &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::DecoderOnlyLlm,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, core)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.loop_body.", "backbone::recurrent_body.");
        km.add_prefix("model.prelude.", "backbone::prelude_proj.");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 12. H-Net Dynamic Chunking Byte-Level Hierarchical Recipe (`hnet`, `hnet_byte`, `dynamic_chunk_hnet`)
/// operating tokenizer-free on raw UTF-8 bytes with Track A1 `flash_attn_varlen` ragged main backbone!
pub struct HNetRecipe;

impl ModelArchitectureRecipe for HNetRecipe {
    fn family_name(&self) -> &'static str {
        "hnet_dynamic_chunking"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["hnet", "hnet_byte", "dynamic_chunk_hnet"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_byte = cfg.raw.get_usize("d_byte").unwrap_or(cfg.hidden_size);
        let d_main = cfg.raw.get_usize("d_main").unwrap_or(cfg.hidden_size);
        let boundary_threshold = cfg.raw.get_f32("boundary_threshold").unwrap_or(0.5);
        let hnet_cfg = HNetConfig {
            d_byte,
            d_main,
            n_main_heads: cfg.num_attention_heads,
            n_main_kv_heads: cfg.num_key_value_heads,
            d_ff_byte: d_byte * 2,
            d_ff_main: cfg.intermediate_size,
            boundary_threshold,
            norm_eps: cfg.rms_norm_eps,
        };
        let block: Arc<dyn PortModule> = Arc::new(HNetBlock::new(ctx, hnet_cfg, &mut rng)?);
        let byte_lm_head = Arc::new(Linear::new(ctx, d_byte, cfg.vocab_size.min(256).max(256), &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::SSM_STATEFUL)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, block)?
            .add_unary_subnet(NetRole::LM_HEAD, byte_lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("hnet.main_backbone.", "backbone::main_backbone.");
        km.add_prefix("hnet.router.", "backbone::router.");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

// ============================================================================
// 2026 Frontier Composite Stack & Recipes (13–18)
// ============================================================================

/// Composable 2026 Frontier Transformer Stack unifying:
/// - Pillar 1: Pluggable [`ResidualConnection`] (`Standard`, `Sinkhorn mHC`, `Raon Helmert mHC`,
///   `GatedResidual`, `Full/Block AttentionResidual`)
/// - Pillar 2: Pluggable [`SequenceMixer`] (`MSA2`, `DSA`, `CSA`, `HCA`, `QSA`, `GatedMla`, `GDN`, `KDA`, `GQA`)
///   with optional 2-Layer Lookahead wiring (`x'_{n-2} -> PORT_LOOKAHEAD_HIDDEN`)
/// - Pillar 3: 6-SPI [`UniversalMoeBlock`] (Latent Bottleneck, Group-Limited TopK, Aux-Loss-Free Bias, Shared Experts)
/// - Pillar 4: Optional [`EngramMemoryBlock`] conditional $O(1)$ N-gram memory
pub struct FrontierCompositeLayer {
    pub mixer: Arc<dyn SequenceMixer>,
    pub moe: UniversalMoeBlock,
    pub conn_attn: Arc<dyn ResidualConnection>,
    pub conn_ffn: Arc<dyn ResidualConnection>,
    pub engram: Option<EngramMemoryBlock>,
}

pub struct FrontierCompositeStack {
    pub layers: Vec<FrontierCompositeLayer>,
    pub num_branches: usize,
    pub use_block_history: bool,
    pub use_two_layer_lookahead: bool,
}

impl Module for FrontierCompositeStack {
    fn param_refs(&self) -> Vec<&synop_compute::DenseTensor> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.mixer.param_refs());
            out.extend(l.conn_attn.connection_param_refs());
            out.extend(l.moe.param_refs());
            out.extend(l.conn_ffn.connection_param_refs());
            if let Some(ref eng) = l.engram {
                out.extend(eng.param_refs());
            }
        }
        out
    }

    fn param_muts(&mut self) -> Vec<&mut synop_compute::DenseTensor> {
        let mut out = Vec::new();
        for l in &mut self.layers {
            out.extend(l.moe.param_muts());
            if let Some(ref mut eng) = l.engram {
                out.extend(eng.param_muts());
            }
        }
        out
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &synop_compute::DenseTensor)> {
        let p = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            out.extend(l.mixer.named_parameters(&format!("{p}layers.{i}.mixer")));
            out.extend(
                l.conn_attn
                    .connection_named_parameters(&format!("{p}layers.{i}.conn_attn")),
            );
            out.extend(l.moe.named_parameters(&format!("{p}layers.{i}.moe")));
            out.extend(
                l.conn_ffn
                    .connection_named_parameters(&format!("{p}layers.{i}.conn_ffn")),
            );
            if let Some(ref eng) = l.engram {
                out.extend(eng.named_parameters(&format!("{p}layers.{i}.engram")));
            }
        }
        out
    }
}

impl PortModule for FrontierCompositeStack {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }

    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> synop_compute::ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> synop_compute::ComputeResult<TensorPacket> {
        let x0 = inputs
            .get(TensorPacket::PORT_INPUT)
            .or_else(|| inputs.get(TensorPacket::PORT_HIDDEN))
            .ok_or(synop_compute::ComputeError::InvalidArgument(
                "FrontierCompositeStack requires 'input' or 'hidden' port",
            ))?;
        let mut state = if self.use_block_history {
            ResidualStreamState::init_depth_history(ctx, x0, 2)?
        } else if self.num_branches > 1 {
            ResidualStreamState::init_multi_branch(ctx, x0, self.num_branches)?
        } else {
            ResidualStreamState::single(x0.clone())
        };

        // Keep per-layer collapsed hidden history for MSA2 2-Layer Lookahead (`x'_{n-2}`).
        let mut lookahead_ring: Vec<synop_compute::DenseTensor> =
            Vec::with_capacity(self.layers.len() + 1);
        lookahead_ring.push(x0.clone());

        let lp = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };

        for (idx, layer) in self.layers.iter().enumerate() {
            let attn_in = layer.conn_attn.prepare_sublayer_input(ctx, &state)?;
            let mut pkt = TensorPacket::single(TensorPacket::PORT_INPUT, attn_in);
            if self.use_two_layer_lookahead && idx >= 2 {
                pkt.insert(PORT_LOOKAHEAD_HIDDEN, lookahead_ring[idx - 2].clone());
            }
            let (out_pkt, _) = layer.mixer.forward_sequence_with_state(
                ctx,
                &pkt,
                None,
                &format!("{lp}layers.{idx}.mixer"),
                overlay,
            )?;
            let attn_out = out_pkt
                .get(TensorPacket::PORT_OUTPUT)
                .ok_or(synop_compute::ComputeError::InvalidArgument(
                    "mixer missing output port",
                ))?;
            state = layer.conn_attn.merge_sublayer_output_with_overlay(
                ctx,
                &state,
                attn_out,
                &format!("{lp}layers.{idx}.conn_attn"),
                overlay,
            )?;

            // Actually inject Engram conditional memory delta into the active residual stream!
            if let Some(ref engram) = layer.engram {
                let cur_h = layer.conn_attn.prepare_sublayer_input(ctx, &state)?;
                let n_tok = cur_h.dims()[0] * cur_h.dims()[1];
                let token_ids: Vec<u32> = if let Some(tid_t) = inputs.get(EngramMemoryBlock::PORT_TOKEN_IDS) {
                    tid_t
                        .to_raw_bytes(ctx)?
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                        .collect()
                } else {
                    (0..n_tok).map(|t| (t as u32 % 128) + 1).collect()
                };
                let (eng_updated, _) = engram.forward_engram_with_overlay(
                    ctx,
                    &cur_h,
                    &token_ids,
                    &format!("{lp}layers.{idx}.engram"),
                    overlay,
                )?;
                let eng_delta = synop_compute::sub(ctx, &eng_updated, &cur_h)?;
                state = layer.conn_attn.merge_sublayer_output_with_overlay(
                    ctx,
                    &state,
                    &eng_delta,
                    &format!("{lp}layers.{idx}.conn_attn"),
                    overlay,
                )?;
            }

            let ffn_in = layer.conn_ffn.prepare_sublayer_input(ctx, &state)?;
            let (ffn_out, _) = layer.moe.forward_moe_with_overlay(
                ctx,
                &ffn_in,
                &format!("{lp}layers.{idx}.moe"),
                overlay,
            )?;
            state = layer.conn_ffn.merge_sublayer_output_with_overlay(
                ctx,
                &state,
                &ffn_out,
                &format!("{lp}layers.{idx}.conn_ffn"),
                overlay,
            )?;

            lookahead_ring.push(layer.conn_ffn.collapse_to_single(ctx, &state)?);
        }

        let final_out = if let Some(last) = self.layers.last() {
            last.conn_ffn.collapse_to_single(ctx, &state)?
        } else {
            x0.clone()
        };
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, final_out))
    }
}

fn default_frontier_moe_cfg(cfg: &HfConfig, d_latent: Option<usize>) -> UniversalMoeConfig {
    let d = cfg.hidden_size;
    let num_experts = cfg.raw.get_usize("num_routed_experts").unwrap_or(4).max(2);
    let top_k = cfg
        .raw
        .get_usize("num_experts_per_tok")
        .unwrap_or(2)
        .min(num_experts)
        .max(1);
    let d_ffn = cfg
        .raw
        .get_usize("moe_intermediate_size")
        .unwrap_or((d * 2).max(16));
    UniversalMoeConfig {
        d_model: d,
        latent_dim: d_latent,
        use_latent_norm: d_latent.is_some(),
        num_routed_experts: num_experts,
        top_k,
        d_ffn_routed: d_ffn,
        num_shared_experts: 1,
        d_ffn_shared: d_ffn,
        gated_shared_expert: false,
        affinity: AffinityKind::Sigmoid,
        selection: RoutingSelection::GroupLimitedTopK {
            num_groups: 2.min(num_experts),
            topk_groups: 1,
        },
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        balance_policy: MoeBalancePolicy::default(),
        dispatch_policy: MoeDispatchPolicy::Dropless,
        bias_update_gamma: 1e-3,
    }
}

fn build_frontier_instance(
    ctx: &ComputeContext,
    cfg: &HfConfig,
    stack: FrontierCompositeStack,
    family_name: &'static str,
    seed: u64,
) -> ModelResult<BuiltArchitecture> {
    let mut rng = SplitMix64::new(seed ^ 0xF00D);
    let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);
    let synop_cfg = cfg.to_synop_model_config(
        ModelArchFamily::HybridSsmAttention,
        ModelRoleCapabilities::CAUSAL_LM
            .union(ModelRoleCapabilities::KV_CACHE)
            .union(ModelRoleCapabilities::MULTILINGUAL)
            .union(ModelRoleCapabilities::MULTI_LORA),
    );
    let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
        .add_port_subnet(NetRole::BACKBONE, Arc::new(stack))?
        .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
        .connect_ports(
            NetRole::BACKBONE,
            TensorPacket::PORT_OUTPUT,
            NetRole::LM_HEAD,
            TensorPacket::PORT_INPUT,
        )?
        .build()?;
    let mut km = WeightKeyMapper::new();
    km.add_prefix("model.layers.", "backbone::layers.");
    km.add_prefix("lm_head.", "lm_head::");
    Ok(BuiltArchitecture {
        instance,
        key_mapper: km,
        family_name,
        model_type: cfg.model_type.clone(),
    })
}

/// 13. DeepSeek-V4 Frontier Recipe (`deepseek_v4`, `deepseek_v4_pro`):
/// Sinkhorn `mHC` + `CSA`/`HCA` Sparse Attention + Aux-Loss-Free Group-Limited `UniversalMoeBlock` + `Engram`.
pub struct DeepSeekV4Recipe;

impl ModelArchitectureRecipe for DeepSeekV4Recipe {
    fn family_name(&self) -> &'static str {
        "deepseek_v4_frontier"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["deepseek_v4", "deepseek_v4_pro"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let variant = if cfg.model_type.contains("pro") {
            SparseAttentionVariant::Hca
        } else {
            SparseAttentionVariant::Csa
        };
        let n_layers = cfg.num_hidden_layers.min(4).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let s_cfg = SparseAttentionConfig {
                variant,
                d_model: d,
                num_q_heads: cfg.num_attention_heads,
                head_dim,
                rotary_dim,
                num_indexer_heads: (cfg.num_attention_heads / 2).max(1),
                indexer_dim: rotary_dim.max(4),
                block_tokens: 4,
                top_k_blocks: 2,
                rope_theta: cfg.rope_theta,
                emit_kl_loss: false,
                use_output_gate: false,
            };
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 1))?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 1) * 0x13),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_sinkhorn(4, 10, seed ^ ((i as u64 + 1) * 0x31))?,
            );
            let conn_ffn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_sinkhorn(4, 10, seed ^ ((i as u64 + 1) * 0x37))?,
            );
            let engram = if i == 0 {
                let e_cfg = EngramConfig {
                    d_model: d,
                    d_mem: (d / 2).max(8),
                    ngram_orders: vec![2, 3],
                    heads_per_order: 2,
                    base_buckets_per_head: 67,
                    residency: MemoryTableResidency::DeviceHbm,
                };
                let canon = Arc::new(LutTokenCanonicalizer::identity(cfg.vocab_size.max(256)));
                Some(EngramMemoryBlock::new(ctx, e_cfg, canon, seed ^ 0xE1)?)
            } else {
                None
            };
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 4,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 14. MiniMax M4 (`MSA2`) Recipe (`minimax_m4`, `minimax_msa2`, `msa2`):
/// 2-Layer Lookahead `MSA2` (Shared-KV MQA + Rotary-Free Value + 4× SoftmaxPool + Shared-LSE KL)
/// + `UniversalMoeBlock` + Shared Expert.
pub struct MiniMaxM4Msa2Recipe;

impl ModelArchitectureRecipe for MiniMaxM4Msa2Recipe {
    fn family_name(&self) -> &'static str {
        "minimax_m4_msa2"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["minimax_m4", "minimax_msa2", "msa2"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(3, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let s_cfg = SparseAttentionConfig::msa2(
                d,
                cfg.num_attention_heads,
                head_dim,
                rotary_dim,
                (cfg.num_attention_heads / 2).max(1),
                rotary_dim.max(4),
                4,
                2,
            );
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 10))?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 10) * 0x17),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: true,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 15. Qwen4 / Qwen3.8-Next Frontier Recipe (`qwen4`, `qwen3_8_next`, `qwen_qsa`):
/// 4-branch `GatedResidualConnection` + 3:1 `GDN` / `QSA` hybrid + `UniversalMoeBlock` + `Engram`.
pub struct Qwen4FrontierRecipe;

impl ModelArchitectureRecipe for Qwen4FrontierRecipe {
    fn family_name(&self) -> &'static str {
        "qwen4_frontier"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["qwen4", "qwen3_8_next", "qwen_qsa"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x404);
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(2, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mixer: Arc<dyn SequenceMixer> = if i % 4 == 3 || i == n_layers - 1 {
                let s_cfg = SparseAttentionConfig {
                    variant: SparseAttentionVariant::Qsa,
                    d_model: d,
                    num_q_heads: cfg.num_attention_heads,
                    head_dim,
                    rotary_dim,
                    num_indexer_heads: (cfg.num_attention_heads / 2).max(1),
                    indexer_dim: rotary_dim.max(4),
                    block_tokens: 4,
                    top_k_blocks: 2,
                    rope_theta: cfg.rope_theta,
                    emit_kl_loss: false,
                    use_output_gate: false,
                };
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 20))?)
            } else {
                let la_cfg = LinearAttentionConfig::for_variant(
                    LinearAttentionVariant::Gdn,
                    d,
                    cfg.num_attention_heads,
                );
                Arc::new(LinearAttention::new(ctx, &la_cfg, &mut rng)?)
            };
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 20) * 0x19),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> =
                Arc::new(GatedResidualConnection::new(ctx, d, 4, seed ^ (i as u64 + 91))?);
            let conn_ffn: Arc<dyn ResidualConnection> =
                Arc::new(GatedResidualConnection::new(ctx, d, 4, seed ^ (i as u64 + 97))?);
            let engram = if i == 0 {
                let e_cfg = EngramConfig {
                    d_model: d,
                    d_mem: (d / 2).max(8),
                    ngram_orders: vec![2],
                    heads_per_order: 2,
                    base_buckets_per_head: 67,
                    residency: MemoryTableResidency::HostOffload,
                };
                let canon = Arc::new(LutTokenCanonicalizer::identity(cfg.vocab_size.max(256)));
                Some(EngramMemoryBlock::new(ctx, e_cfg, canon, seed ^ 0xE2)?)
            } else {
                None
            };
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 4,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 16. Moonshot Kimi K3 Recipe (`kimi_k3`, `kimi_attnres`):
/// Block `AttentionResidualConnection` + `KDA` / `GatedMla` hybrid + `UniversalMoeBlock`.
pub struct KimiK3Recipe;

impl ModelArchitectureRecipe for KimiK3Recipe {
    fn family_name(&self) -> &'static str {
        "kimi_k3_attnres"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["kimi_k3", "kimi_attnres"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0xC3C3);
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(2, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mixer: Arc<dyn SequenceMixer> = if i % 2 == 0 {
                let la_cfg = LinearAttentionConfig::for_variant(
                    LinearAttentionVariant::Kda,
                    d,
                    cfg.num_attention_heads,
                );
                Arc::new(LinearAttention::new(ctx, &la_cfg, &mut rng)?)
            } else {
                let s_cfg = SparseAttentionConfig::gated_mla(
                    d,
                    cfg.num_attention_heads,
                    head_dim,
                    rotary_dim,
                    4,
                    2,
                );
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 30))?)
            };
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 30) * 0x1D),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> = Arc::new(
                AttentionResidualConnection::block_attn_res(d, seed ^ (i as u64 + 51)),
            );
            let conn_ffn: Arc<dyn ResidualConnection> = Arc::new(
                AttentionResidualConnection::block_attn_res(d, seed ^ (i as u64 + 59)),
            );
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: true,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 17. KRAFTON Raon Recipe (`raon`, `raon_mhc`, `krafton_raon`):
/// Zero-iteration closed-form **Helmert-Radial `mHC`** (`RaonHelmertRadialProjector`)
/// + `DSA` Sparse Attention + `UniversalMoeBlock`.
pub struct RaonHelmertMhcRecipe;

impl ModelArchitectureRecipe for RaonHelmertMhcRecipe {
    fn family_name(&self) -> &'static str {
        "krafton_raon_mhc"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["raon", "raon_mhc", "krafton_raon"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.min(4).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let s_cfg = SparseAttentionConfig {
                variant: SparseAttentionVariant::Dsa,
                d_model: d,
                num_q_heads: cfg.num_attention_heads,
                head_dim,
                rotary_dim,
                num_indexer_heads: (cfg.num_attention_heads / 2).max(1),
                indexer_dim: rotary_dim.max(4),
                block_tokens: 4,
                top_k_blocks: 2,
                rope_theta: cfg.rope_theta,
                emit_kl_loss: false,
                use_output_gate: false,
            };
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 40))?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 40) * 0x23),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_raon_helmert(4, 0.0, seed ^ ((i as u64 + 40) * 0x41))?,
            );
            let conn_ffn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_raon_helmert(4, 0.0, seed ^ ((i as u64 + 40) * 0x47))?,
            );
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 4,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 18. NVIDIA Nemotron Latent MoE Recipe (`nemotron_latent_moe`, `latent_moe`):
/// `LatentBottleneckProjector` ($D \to d_{\text{lat}} = D/4 \to D$) `UniversalMoeBlock` + `GQA`.
pub struct NemotronLatentMoeRecipe;

impl ModelArchitectureRecipe for NemotronLatentMoeRecipe {
    fn family_name(&self) -> &'static str {
        "nemotron_latent_moe"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["nemotron_latent_moe", "latent_moe"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x7777);
        let d = cfg.hidden_size;
        let d_latent = cfg.raw.get_usize("moe_latent_size").unwrap_or((d / 4).max(4));
        let n_layers = cfg.num_hidden_layers.min(4).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, Some(d_latent)),
                seed ^ ((i as u64 + 50) * 0x29),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 19. LLaDA / Dream Bidirectional Masked Discrete Diffusion LLM Recipe (`llada`, `llada_moe`, `dream`):
/// Full-Bidirectional GQA (`AttentionMaskMode::Bidirectional`) + RoPE + `UniversalMoeBlock` / FFN.
pub struct LLaDARecipe;

impl ModelArchitectureRecipe for LLaDARecipe {
    fn family_name(&self) -> &'static str {
        "llada_discrete_diffusion"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["llada", "llada_moe", "dream"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x11AD);
        let d = cfg.hidden_size;
        let n_layers = cfg.num_hidden_layers.min(4).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            attn_cfg.mask_mode = AttentionMaskMode::Bidirectional;
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 60) * 0x2F),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 20. TiDAR ("Think in Diffusion, Talk in Autoregression") Hybrid Recipe (`tidar`, `tidar_hybrid`):
/// Uses `AttentionMaskMode::HybridPrefixBidirectional { prefix_len, block_len }` so ONE forward
/// pass simultaneously performs causal AR verification on the clean prefix AND bidirectional
/// block diffusion drafting on the suffix!
pub struct TiDARRecipe;

impl ModelArchitectureRecipe for TiDARRecipe {
    fn family_name(&self) -> &'static str {
        "tidar_hybrid_dlm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["tidar", "tidar_hybrid"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x71DA);
        let d = cfg.hidden_size;
        let prefix_len = cfg.raw.get_usize("tidar_prefix_len").unwrap_or(4);
        let block_len = cfg.raw.get_usize("tidar_block_len").unwrap_or(4).max(1);
        let n_layers = cfg.num_hidden_layers.min(4).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            attn_cfg.mask_mode = AttentionMaskMode::HybridPrefixBidirectional {
                prefix_len,
                block_len,
            };
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 70) * 0x35),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 21. DiffusionGemma / BD3-LM Block-Diffusion Recipe (`diffusion_gemma`, `gemma_dlm`):
/// Combines Gemma QK-RMSNorm + Logit Softcap (`30.0`) with `AttentionMaskMode::BlockDiffusion { block_size }`
/// for exact prefix KV-cache reuse across semi-AR diffusion blocks!
pub struct DiffusionGemmaRecipe;

impl ModelArchitectureRecipe for DiffusionGemmaRecipe {
    fn family_name(&self) -> &'static str {
        "diffusion_gemma_block_dlm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["diffusion_gemma", "gemma_dlm"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x6E3A);
        let d = cfg.hidden_size;
        let block_size = cfg.raw.get_usize("diffusion_block_size").unwrap_or(4).max(1);
        let softcap = cfg.raw.get_f32("attn_logit_softcapping").unwrap_or(30.0);
        let n_layers = cfg.num_hidden_layers.min(4).max(1);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            attn_cfg.mask_mode = AttentionMaskMode::BlockDiffusion { block_size };
            attn_cfg.qk_norm = true;
            attn_cfg.logit_softcap = Some(softcap);
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 80) * 0x3B),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

// ============================================================================
// 22–26: Special-Domain Architecture Recipes (SNN, GNN/GPS, 2D FNO, Conformer, TTT/Titans)
// ============================================================================

#[inline]
fn philox_init_rng(seed: u64, recipe_salt: u64) -> SplitMix64 {
    SplitMix64::from_philox_key(PhiloxKey::from_seed_domain(
        seed ^ recipe_salt,
        RngDomain::WEIGHT_INIT,
    ))
}

fn build_single_port_backbone_instance(
    ctx: &ComputeContext,
    cfg: &HfConfig,
    backbone: Arc<dyn PortModule>,
    family: ModelArchFamily,
    caps: ModelRoleCapabilities,
    family_name: &'static str,
    seed: u64,
) -> ModelResult<BuiltArchitecture> {
    let mut rng = philox_init_rng(seed, 0x5EC1);
    let head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);
    let synop_cfg = cfg.to_synop_model_config(family, caps);
    let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
        .add_port_subnet(NetRole::BACKBONE, backbone)?
        .add_unary_subnet(NetRole::LM_HEAD, head)?
        .connect_ports(
            NetRole::BACKBONE,
            TensorPacket::PORT_OUTPUT,
            NetRole::LM_HEAD,
            TensorPacket::PORT_INPUT,
        )?
        .build()?;
    let mut km = WeightKeyMapper::new();
    km.add_prefix("backbone.", "backbone::");
    km.add_prefix("head.", "lm_head::");
    Ok(BuiltArchitecture {
        instance,
        key_mapper: km,
        family_name,
        model_type: cfg.model_type.clone(),
    })
}

/// Builds a standalone domain-native `PortModule` DAG (no spurious `LM_HEAD`) for models whose
/// backbone emits terminal outputs directly (e.g. RNN-T `[T, V]`, 3DGS `[H, W, 3]`, NeRF `[N, 4]`).
fn build_standalone_port_recipe_instance(
    ctx: &ComputeContext,
    cfg: &HfConfig,
    backbone: Arc<dyn PortModule>,
    family: ModelArchFamily,
    caps: ModelRoleCapabilities,
    family_name: &'static str,
) -> ModelResult<BuiltArchitecture> {
    let synop_cfg = cfg.to_synop_model_config(family, caps);
    let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
        .add_port_subnet(NetRole::BACKBONE, backbone)?
        .build()?;
    let mut km = WeightKeyMapper::new();
    km.add_prefix("backbone.", "backbone::");
    Ok(BuiltArchitecture {
        instance,
        key_mapper: km,
        family_name,
        model_type: cfg.model_type.clone(),
    })
}

/// 22. Spikformer SNN Recipe (`spikformer`, `snn_transformer`, `snn`).
pub struct SpikformerRecipe;

impl ModelArchitectureRecipe for SpikformerRecipe {
    fn family_name(&self) -> &'static str {
        "spikformer_snn"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["spikformer", "snn_transformer", "snn"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x5A1C);
        let spk_cfg = SpikformerConfig {
            hidden_size: cfg.hidden_size,
            num_heads: cfg.num_attention_heads.max(1),
            ffn_hidden: cfg.intermediate_size,
            num_timesteps: cfg.raw.get_usize("snn_timesteps").unwrap_or(4).max(1),
            beta: cfg.raw.get_f32("snn_beta").unwrap_or(0.85),
            threshold: cfg.raw.get_f32("snn_threshold").unwrap_or(1.0),
        };
        let blk = Arc::new(SpikformerBlock::new(ctx, spk_cfg, &mut rng)?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::SpikingNeuralNet,
            ModelRoleCapabilities::SPIKING_STATE,
            self.family_name(),
            seed,
        )
    }
}

/// 23. Graph Transformer GPS Recipe (`graph_gps`, `graph_transformer`, `gatv2`).
pub struct GraphTransformerGpsRecipe;

impl ModelArchitectureRecipe for GraphTransformerGpsRecipe {
    fn family_name(&self) -> &'static str {
        "graph_transformer_gps"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["graph_gps", "graph_transformer", "gatv2"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x6A72);
        let blk = Arc::new(GraphTransformerGpsBlock::new(
            ctx,
            cfg.hidden_size,
            cfg.num_attention_heads.max(1),
            cfg.intermediate_size,
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities::ENCODER_ONLY,
            self.family_name(),
            seed,
        )
    }
}

/// 24. 2D Fourier Neural Operator Recipe (`fno2d`, `fourier_neural_operator`).
pub struct Fno2dPdeRecipe;

impl ModelArchitectureRecipe for Fno2dPdeRecipe {
    fn family_name(&self) -> &'static str {
        "fno2d_pde"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["fno2d", "fourier_neural_operator"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xF402);
        let gh = cfg.raw.get_usize("grid_height").unwrap_or(4).max(2);
        let gw = cfg.raw.get_usize("grid_width").unwrap_or(4).max(2);
        let mh = cfg.raw.get_usize("modes_h").unwrap_or(2).min(gh).max(1);
        let mw = cfg.raw.get_usize("modes_w").unwrap_or(2).min(gw).max(1);
        let blk = Arc::new(Fno2dBlock::new(ctx, cfg.hidden_size, gh, gw, mh, mw, &mut rng)?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::NeuralOperatorPde,
            ModelRoleCapabilities::ENCODER_ONLY,
            self.family_name(),
            seed,
        )
    }
}

/// 25. Conformer Audio Recipe (`conformer`, `whisper_conformer`, `audio_conformer`).
pub struct ConformerAudioRecipe;

impl ModelArchitectureRecipe for ConformerAudioRecipe {
    fn family_name(&self) -> &'static str {
        "conformer_audio"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["conformer", "whisper_conformer", "audio_conformer"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xC0AF);
        let k = cfg.raw.get_usize("conv_kernel_size").unwrap_or(5);
        let odd_k = if k % 2 == 0 { k + 1 } else { k.max(3) };
        let blk = Arc::new(ConformerBlock::new(
            ctx,
            cfg.hidden_size,
            cfg.num_attention_heads.max(1),
            cfg.intermediate_size,
            odd_k,
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::AudioSpeech,
            ModelRoleCapabilities::AUDIO_INPUT.union(ModelRoleCapabilities::ENCODER_ONLY),
            self.family_name(),
            seed,
        )
    }
}

/// 26. Test-Time Training / Titans Recipe (`ttt`, `ttt_linear`, `titans`).
pub struct TttTitansRecipe;

impl ModelArchitectureRecipe for TttTitansRecipe {
    fn family_name(&self) -> &'static str {
        "ttt_linear_titans"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["ttt", "ttt_linear", "titans"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x7771);
        let mb = cfg.raw.get_usize("ttt_mini_batch_size").unwrap_or(4).max(1);
        let base_lr = cfg.raw.get_f32("ttt_base_lr").unwrap_or(0.1);
        let blk = Arc::new(TttLinearBlock::new(ctx, cfg.hidden_size, mb, base_lr, &mut rng)?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM.union(ModelRoleCapabilities::SSM_STATEFUL),
            self.family_name(),
            seed,
        )
    }
}

/// 27. `timm`/`torchvision` Modern Vision Recipe (`convnext`, `convnextv2`, `swin`, `mobilenet_v3`, `efficientnet`).
pub struct ConvNeXtVisionRecipe;

impl ModelArchitectureRecipe for ConvNeXtVisionRecipe {
    fn family_name(&self) -> &'static str {
        "convnext_vision_timm"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["convnext", "convnextv2", "swin", "mobilenet_v3", "efficientnet"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xC0A7);
        let gh = cfg.raw.get_usize("grid_height").unwrap_or(4).max(2);
        let gw = cfg.raw.get_usize("grid_width").unwrap_or(4).max(2);
        let k = cfg.raw.get_usize("kernel_size").unwrap_or(7).max(3);
        let blk = Arc::new(ConvNeXtBlock::new(
            ctx,
            cfg.hidden_size,
            gh,
            gw,
            k,
            4,
            1e-6,
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::VisionTransformer,
            ModelRoleCapabilities::VISION_INPUT.union(ModelRoleCapabilities::ENCODER_ONLY),
            self.family_name(),
            seed,
        )
    }
}

/// 28. RNN-Transducer ASR Recipe (`rnnt_conformer`, `conformer_rnnt`, `transducer_asr`).
pub struct RnntConformerAsrRecipe;

impl ModelArchitectureRecipe for RnntConformerAsrRecipe {
    fn family_name(&self) -> &'static str {
        "rnnt_conformer_asr"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["rnnt_conformer", "conformer_rnnt", "transducer_asr"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xA5A7);
        let joint_dim = cfg.raw.get_usize("joint_dim").unwrap_or(cfg.hidden_size).max(8);
        let vocab = cfg.vocab_size.max(8);
        let blank_id = cfg.raw.get_usize("blank_id").unwrap_or(0).min(vocab - 1);
        let blk = Arc::new(RnntTransducerModel::new(
            ctx,
            cfg.hidden_size,
            joint_dim,
            vocab,
            blank_id,
            &mut rng,
        )?);
        build_standalone_port_recipe_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::AudioSpeech,
            ModelRoleCapabilities::AUDIO_INPUT,
            self.family_name(),
        )
    }
}

/// 29. 3D Gaussian Splatting Recipe (`gaussian_splatting`, `3dgs`, `gsplat`).
pub struct GaussianSplatting3dRecipe;

impl ModelArchitectureRecipe for GaussianSplatting3dRecipe {
    fn family_name(&self) -> &'static str {
        "gaussian_splatting_3d"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["gaussian_splatting", "3dgs", "gsplat"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x3D65);
        let n_gauss = cfg.raw.get_usize("num_gaussians").unwrap_or(32).max(1);
        let blk = Arc::new(GaussianSplat3dScene::new(ctx, n_gauss, &mut rng)?);
        build_standalone_port_recipe_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::GeometricEquivariant3d,
            ModelRoleCapabilities::GEOMETRIC_3D,
            self.family_name(),
        )
    }
}

/// 30. Instant-NGP Multi-Resolution HashGrid NeRF Recipe (`instant_ngp`, `nerf_hashgrid`, `nerf`).
pub struct InstantNgpNerfRecipe;

impl ModelArchitectureRecipe for InstantNgpNerfRecipe {
    fn family_name(&self) -> &'static str {
        "instant_ngp_nerf"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["instant_ngp", "nerf_hashgrid", "nerf"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xAE4F);
        let hg_cfg = HashGridConfig {
            num_levels: cfg.raw.get_usize("num_levels").unwrap_or(4).max(1),
            table_size: cfg.raw.get_usize("table_size").unwrap_or(512).max(16),
            feat_dim: cfg.raw.get_usize("feat_dim").unwrap_or(2).max(1),
            base_resolution: cfg.raw.get_usize("base_resolution").unwrap_or(4).max(2) as u32,
            per_level_scale: cfg.raw.get_f32("per_level_scale").unwrap_or(1.5),
        };
        let blk = Arc::new(InstantNgpNerfModel::new(ctx, hg_cfg, cfg.hidden_size.max(16), &mut rng)?);
        build_standalone_port_recipe_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::GeometricEquivariant3d,
            ModelRoleCapabilities::GEOMETRIC_3D,
            self.family_name(),
        )
    }
}

/// 31. AELIF (Adaptive Exponential LIF / AdEx) Neuromorphic Recipe (`aelif_snn`, `adex_snn`).
pub struct AelifNeuromorphicRecipe;

impl ModelArchitectureRecipe for AelifNeuromorphicRecipe {
    fn family_name(&self) -> &'static str {
        "aelif_neuromorphic_snn"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["aelif_snn", "adex_snn"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xAE1F);
        let t_steps = cfg.raw.get_usize("time_steps").unwrap_or(6).max(1);
        let blk = Arc::new(AelifSpikingBlock::new(
            ctx,
            cfg.hidden_size,
            t_steps,
            AelifParams::adapting(),
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::SpikingNeuralNet,
            ModelRoleCapabilities::SPIKING_STATE,
            self.family_name(),
            seed,
        )
    }
}
