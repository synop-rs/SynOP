use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;

use synop_model::{
    AelifNeuromorphicRecipe, ByteLevelBpeTokenizer, CausalGqaDecoderRecipe, ConformerAudioRecipe,
    ConvNeXtVisionRecipe, DeepSeekMlaRecipe, DeepSeekV4Recipe, DenseF32ModalityCodec,
    DiffusionFlowDiTRecipe, DiffusionGemmaRecipe, Fno2dPdeRecipe, GaussianSplatting3dRecipe,
    GgufWeightSource, GraphTransformerGpsRecipe, HNetRecipe, HybridSsmRecipe,
    InstantNgpNerfRecipe, JsonValue, KimiK3Recipe, LLaDARecipe, LinearAttentionHybridRecipe,
    LoopedTransformerRecipe, MiniMaxM4Msa2Recipe, ModalityCodecRegistry, ModalityInputCodec,
    ModalityPayload, ModelArchitectureRecipe, MultilingualEncDecRecipe,
    MultilingualEncoderRecipe, MultimodalVlmRecipe, NemotronLatentMoeRecipe, PhysicalVlaRecipe,
    QatStePolicy, Qwen4FrontierRecipe, RaonHelmertMhcRecipe, RnntConformerAsrRecipe,
    SafetensorsWeightSource, ShardedWeightManifest, SpecialTokenIds, SpikformerRecipe,
    SurrogateKind, TiDARRecipe, TokenizerBackend, TokenizerRegistry, TttTitansRecipe,
    UnigramTokenizer, WeightKeyMapper, WeightKeyRule, WeightSource, WordPieceTokenizer,
    WorldModelRecipe, gpt2_byte_to_unicode as rust_gpt2_byte_to_unicode,
};

use crate::{NativeTensor, cpu_ctx};

use super::config_state::{NativeBuiltArchitecture, model_err, parse_modality_kind};
use super::modality_transforms::NativeTokenizer;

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
