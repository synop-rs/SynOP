use std::collections::BTreeMap;
use std::sync::Arc;

use synop_compute::ComputeContext;

use crate::json::JsonValue;
use crate::topology::{
    ModelArchFamily, ModelConfig, ModelError, ModelInstance, ModelResult, ModelRoleCapabilities,
};

use super::frontier_models::{
    DiffusionGemmaRecipe, KimiK3Recipe, LLaDARecipe, NemotronLatentMoeRecipe,
    RaonHelmertMhcRecipe, TiDARRecipe,
};
use super::frontier_stack::{DeepSeekV4Recipe, MiniMaxM4Msa2Recipe, Qwen4FrontierRecipe};
use super::language_multimodal::{
    CausalGqaDecoderRecipe, DeepSeekMlaRecipe, DiffusionFlowDiTRecipe, MultilingualEncDecRecipe,
    MultilingualEncoderRecipe, MultimodalVlmRecipe,
};
use super::sequence_embodied::{
    HNetRecipe, HybridSsmRecipe, LinearAttentionHybridRecipe, LoopedTransformerRecipe,
    PhysicalVlaRecipe, WorldModelRecipe,
};
use super::special_domains::{
    AelifNeuromorphicRecipe, ConformerAudioRecipe, ConvNeXtVisionRecipe, Fno2dPdeRecipe,
    GaussianSplatting3dRecipe, GraphTransformerGpsRecipe, InstantNgpNerfRecipe,
    RnntConformerAsrRecipe, SpikformerRecipe, TttTitansRecipe,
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
