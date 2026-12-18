//! HuggingFace `config.json` -> SynOP Canonical IR (`SynopCanonicalModel`) ingester (`HfIngest`).
//!
//! Zero-dependency JSON ingestion (via `crate::ir::parse_json`) covering all 11 major
//! HuggingFace model architecture families:
//! 1. `llama` (`LlamaForCausalLM`)
//! 2. `qwen2` / `qwen3` (`Qwen2ForCausalLM`, `Qwen3ForCausalLM`)
//! 3. `mistral` (`MistralForCausalLM`)
//! 4. `gemma` / `gemma2` / `gemma3` (`Gemma2ForCausalLM`, `Gemma3ForConditionalGeneration`)
//! 5. `deepseek_v2` / `deepseek_v3` (`MlaAttention` + `MoeBlock`)
//! 6. `mixtral` (`MultiHeadAttention` + `MoeBlock`)
//! 7. `mamba` / `mamba2` (`SsmMamba`)
//! 8. `gpt2` / `gpt_neox` (`LayerNorm` + `GeluMlp`)
//! 9. `vit` / `dinov2` / `siglip` (`Conv2d` patch embed + `LayerNorm` + `MHA` + `GeluMlp`)
//! 10. `whisper` (`Conv2d` audio stem + encoder blocks)
//! 11. `dit` / `flux` (Diffusion Transformer blocks)
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in production paths.

#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ir::{
    parse_json, CanonicalDType, FrameworkDialect, GraphOp, IrNode, JsonVal, LayerKind,
    SynopCanonicalModel, TranslateError, TranslateResult,
};

/// Default cap on expanded transformer/SSM layers in IR (full expansion when `num_hidden_layers <= 64`).
pub const DEFAULT_MAX_EXPANDED_LAYERS: usize = 64;

/// Supported canonical HuggingFace architecture family identifiers.
pub const SUPPORTED_HF_FAMILIES: &[&str] = &[
    "llama",
    "qwen2",
    "qwen3",
    "mistral",
    "gemma",
    "gemma2",
    "gemma3",
    "deepseek_v2",
    "deepseek_v3",
    "mixtral",
    "mamba",
    "mamba2",
    "gpt2",
    "gpt_neox",
    "vit",
    "dinov2",
    "siglip",
    "whisper",
    "dit",
    "flux",
];

/// Stateless facade for ingesting HuggingFace `config.json` manifests into [`SynopCanonicalModel`].
#[derive(Debug, Clone, Copy, Default)]
pub struct HfIngest;

impl HfIngest {
    /// Returns the list of supported HuggingFace architecture family keys.
    pub fn supported_families() -> &'static [&'static str] {
        SUPPORTED_HF_FAMILIES
    }

    /// Parses a HuggingFace `config.json` into a complete [`SynopCanonicalModel`] using
    /// [`DEFAULT_MAX_EXPANDED_LAYERS`] (`64`).
    pub fn ingest_config_json(
        config_json: &str,
        model_name_override: Option<&str>,
    ) -> TranslateResult<SynopCanonicalModel> {
        ingest_hf_config_json(config_json, model_name_override)
    }

    /// Parses a HuggingFace `config.json` with an explicit `max_expanded_layers` cap.
    pub fn ingest_config_json_with_max_layers(
        config_json: &str,
        model_name_override: Option<&str>,
        max_expanded_layers: usize,
    ) -> TranslateResult<SynopCanonicalModel> {
        ingest_hf_config_json_with_max_layers(config_json, model_name_override, max_expanded_layers)
    }
}

/// Parses a HuggingFace `config.json` string into a complete [`SynopCanonicalModel`]
/// (inputs, outputs, layers, SSA nodes, metadata, and canonical parameters).
///
/// Expands all `num_hidden_layers` when `<= 64`, capping cleanly at `64` otherwise.
pub fn ingest_hf_config_json(
    config_json: &str,
    model_name_override: Option<&str>,
) -> TranslateResult<SynopCanonicalModel> {
    ingest_hf_config_json_with_max_layers(
        config_json,
        model_name_override,
        DEFAULT_MAX_EXPANDED_LAYERS,
    )
}

/// Parses a HuggingFace `config.json` string into a [`SynopCanonicalModel`] with a configurable
/// `max_expanded_layers` cap on repeated block expansion.
pub fn ingest_hf_config_json_with_max_layers(
    config_json: &str,
    model_name_override: Option<&str>,
    max_expanded_layers: usize,
) -> TranslateResult<SynopCanonicalModel> {
    if max_expanded_layers == 0 {
        return Err(TranslateError::InvalidArgument(
            "max_expanded_layers must be >= 1".to_owned(),
        ));
    }

    let root = parse_json(config_json)?;
    let root_obj = root.as_obj().ok_or_else(|| {
        TranslateError::ParseError("HuggingFace config.json root must be a JSON object".to_owned())
    })?;

    let first_arch = root_obj
        .get("architectures")
        .and_then(JsonVal::as_arr)
        .and_then(|arr| arr.first())
        .and_then(JsonVal::as_str);

    let raw_model_type = root_obj.get("model_type").and_then(JsonVal::as_str);

    if raw_model_type.is_none() && first_arch.is_none() {
        return Err(TranslateError::ParseError(
            "HuggingFace config.json must contain `model_type` or `architectures`".to_owned(),
        ));
    }

    let family = classify_family(raw_model_type, first_arch)?;

    // Support nested sub-configs used by multimodal HF configs (e.g. Gemma3 `text_config`,
    // SigLIP `vision_config`).
    let nested_obj: Option<&BTreeMap<String, JsonVal>> = match family {
        HfFamily::Gemma | HfFamily::Gemma2 | HfFamily::Gemma3 => {
            root_obj.get("text_config").and_then(JsonVal::as_obj)
        }
        HfFamily::Vit | HfFamily::Dinov2 | HfFamily::Siglip => {
            root_obj.get("vision_config").and_then(JsonVal::as_obj)
        }
        _ => None,
    };

    let cfg = ConfigReader {
        primary: root_obj,
        fallback: nested_obj,
    };

    let model_name = match model_name_override.map(str::trim).filter(|s| !s.is_empty()) {
        Some(override_name) => override_name.to_owned(),
        None => first_arch
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| family.default_model_name().to_owned()),
    };

    let mut model = SynopCanonicalModel::new(
        model_name,
        FrameworkDialect::HuggingFace,
        family.canonical_name(),
    );

    if let Some(mt) = raw_model_type {
        model.metadata.insert("hf_model_type".to_owned(), mt.to_owned());
    }
    if let Some(arch) = first_arch {
        model
            .metadata
            .insert("hf_architecture".to_owned(), arch.to_owned());
    }
    if let Some(td) = cfg.get_str(&["torch_dtype", "dtype"]) {
        model.metadata.insert("torch_dtype".to_owned(), td.to_owned());
    }

    match family {
        HfFamily::Llama => build_llama_or_mistral(&mut model, &cfg, family, max_expanded_layers)?,
        HfFamily::Mistral => build_llama_or_mistral(&mut model, &cfg, family, max_expanded_layers)?,
        HfFamily::Qwen2 | HfFamily::Qwen3 => {
            build_qwen(&mut model, &cfg, family, max_expanded_layers)?
        }
        HfFamily::Gemma | HfFamily::Gemma2 | HfFamily::Gemma3 => {
            build_gemma(&mut model, &cfg, family, max_expanded_layers)?
        }
        HfFamily::DeepseekV2 | HfFamily::DeepseekV3 => {
            build_deepseek(&mut model, &cfg, max_expanded_layers)?
        }
        HfFamily::Mixtral => build_mixtral(&mut model, &cfg, max_expanded_layers)?,
        HfFamily::Mamba | HfFamily::Mamba2 => build_mamba(&mut model, &cfg, max_expanded_layers)?,
        HfFamily::Gpt2 | HfFamily::GptNeox => {
            build_gpt(&mut model, &cfg, family, max_expanded_layers)?
        }
        HfFamily::Vit | HfFamily::Dinov2 | HfFamily::Siglip => {
            build_vit_family(&mut model, &cfg, max_expanded_layers)?
        }
        HfFamily::Whisper => build_whisper(&mut model, &cfg, max_expanded_layers)?,
        HfFamily::Dit | HfFamily::Flux => {
            build_dit_or_flux(&mut model, &cfg, family, max_expanded_layers)?
        }
    }

    model.synthesize_canonical_params();
    Ok(model)
}

// ============================================================================
// Architecture Family Classification & Config Reader Helpers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum HfFamily {
    Llama,
    Qwen2,
    Qwen3,
    Mistral,
    Gemma,
    Gemma2,
    Gemma3,
    DeepseekV2,
    DeepseekV3,
    Mixtral,
    Mamba,
    Mamba2,
    Gpt2,
    GptNeox,
    Vit,
    Dinov2,
    Siglip,
    Whisper,
    Dit,
    Flux,
}

impl HfFamily {
    fn canonical_name(self) -> &'static str {
        match self {
            Self::Llama => "llama",
            Self::Qwen2 => "qwen2",
            Self::Qwen3 => "qwen3",
            Self::Mistral => "mistral",
            Self::Gemma => "gemma",
            Self::Gemma2 => "gemma2",
            Self::Gemma3 => "gemma3",
            Self::DeepseekV2 => "deepseek_v2",
            Self::DeepseekV3 => "deepseek_v3",
            Self::Mixtral => "mixtral",
            Self::Mamba => "mamba",
            Self::Mamba2 => "mamba2",
            Self::Gpt2 => "gpt2",
            Self::GptNeox => "gpt_neox",
            Self::Vit => "vit",
            Self::Dinov2 => "dinov2",
            Self::Siglip => "siglip",
            Self::Whisper => "whisper",
            Self::Dit => "dit",
            Self::Flux => "flux",
        }
    }

    fn default_model_name(self) -> &'static str {
        match self {
            Self::Llama => "LlamaForCausalLM",
            Self::Qwen2 => "Qwen2ForCausalLM",
            Self::Qwen3 => "Qwen3ForCausalLM",
            Self::Mistral => "MistralForCausalLM",
            Self::Gemma => "GemmaForCausalLM",
            Self::Gemma2 => "Gemma2ForCausalLM",
            Self::Gemma3 => "Gemma3ForCausalLM",
            Self::DeepseekV2 => "DeepseekV2ForCausalLM",
            Self::DeepseekV3 => "DeepseekV3ForCausalLM",
            Self::Mixtral => "MixtralForCausalLM",
            Self::Mamba => "MambaForCausalLM",
            Self::Mamba2 => "Mamba2ForCausalLM",
            Self::Gpt2 => "GPT2LMHeadModel",
            Self::GptNeox => "GPTNeoXForCausalLM",
            Self::Vit => "ViTModel",
            Self::Dinov2 => "Dinov2Model",
            Self::Siglip => "SiglipVisionModel",
            Self::Whisper => "WhisperEncoder",
            Self::Dit => "DiTTransformer2DModel",
            Self::Flux => "FluxTransformer2DModel",
        }
    }
}

fn classify_family(
    raw_model_type: Option<&str>,
    first_arch: Option<&str>,
) -> TranslateResult<HfFamily> {
    if let Some(mt) = raw_model_type {
        let m = mt.trim().to_ascii_lowercase();
        let matched = match m.as_str() {
            "llama" | "llama2" | "llama3" | "codellama" => Some(HfFamily::Llama),
            "qwen2" | "qwen2_5" | "qwen2_moe" => Some(HfFamily::Qwen2),
            "qwen3" | "qwen3_moe" => Some(HfFamily::Qwen3),
            "mistral" => Some(HfFamily::Mistral),
            "gemma" => Some(HfFamily::Gemma),
            "gemma2" => Some(HfFamily::Gemma2),
            "gemma3" | "gemma3_text" => Some(HfFamily::Gemma3),
            "deepseek_v2" | "deepseek2" => Some(HfFamily::DeepseekV2),
            "deepseek_v3" | "deepseek3" => Some(HfFamily::DeepseekV3),
            "mixtral" => Some(HfFamily::Mixtral),
            "mamba" => Some(HfFamily::Mamba),
            "mamba2" => Some(HfFamily::Mamba2),
            "gpt2" | "gpt_bigcode" => Some(HfFamily::Gpt2),
            "gpt_neox" | "gptj" => Some(HfFamily::GptNeox),
            "vit" | "vit_mae" | "deit" => Some(HfFamily::Vit),
            "dinov2" => Some(HfFamily::Dinov2),
            "siglip" | "siglip_vision_model" => Some(HfFamily::Siglip),
            "whisper" => Some(HfFamily::Whisper),
            "dit" | "dit_transformer_2d" | "pixart" => Some(HfFamily::Dit),
            "flux" | "flux_transformer" | "flux_transformer_2d" => Some(HfFamily::Flux),
            _ => None,
        };
        if let Some(fam) = matched {
            return Ok(fam);
        }
    }

    if let Some(arch) = first_arch {
        let a = arch.trim().to_ascii_lowercase();
        if a.contains("deepseekv3") || a.contains("deepseek_v3") {
            return Ok(HfFamily::DeepseekV3);
        }
        if a.contains("deepseekv2") || a.contains("deepseek_v2") {
            return Ok(HfFamily::DeepseekV2);
        }
        if a.contains("mixtral") {
            return Ok(HfFamily::Mixtral);
        }
        if a.contains("mistral") {
            return Ok(HfFamily::Mistral);
        }
        if a.contains("qwen3") {
            return Ok(HfFamily::Qwen3);
        }
        if a.contains("qwen2") {
            return Ok(HfFamily::Qwen2);
        }
        if a.contains("gemma3") {
            return Ok(HfFamily::Gemma3);
        }
        if a.contains("gemma2") {
            return Ok(HfFamily::Gemma2);
        }
        if a.contains("gemma") {
            return Ok(HfFamily::Gemma);
        }
        if a.contains("llama") {
            return Ok(HfFamily::Llama);
        }
        if a.contains("mamba2") {
            return Ok(HfFamily::Mamba2);
        }
        if a.contains("mamba") {
            return Ok(HfFamily::Mamba);
        }
        if a.contains("gptneox") || a.contains("gpt_neox") {
            return Ok(HfFamily::GptNeox);
        }
        if a.contains("gpt2") {
            return Ok(HfFamily::Gpt2);
        }
        if a.contains("dinov2") {
            return Ok(HfFamily::Dinov2);
        }
        if a.contains("siglip") {
            return Ok(HfFamily::Siglip);
        }
        if a.contains("vit") {
            return Ok(HfFamily::Vit);
        }
        if a.contains("whisper") {
            return Ok(HfFamily::Whisper);
        }
        if a.contains("flux") {
            return Ok(HfFamily::Flux);
        }
        if a.contains("dit") {
            return Ok(HfFamily::Dit);
        }
    }

    Err(TranslateError::UnsupportedDialect(format!(
        "unsupported HuggingFace model_type `{}` / architecture `{}`",
        raw_model_type.unwrap_or("<none>"),
        first_arch.unwrap_or("<none>")
    )))
}

struct ConfigReader<'a> {
    primary: &'a BTreeMap<String, JsonVal>,
    fallback: Option<&'a BTreeMap<String, JsonVal>>,
}

impl<'a> ConfigReader<'a> {
    fn get(&self, keys: &[&str]) -> Option<&'a JsonVal> {
        for k in keys {
            if let Some(v) = self.primary.get(*k) {
                if !matches!(v, JsonVal::Null) {
                    return Some(v);
                }
            }
        }
        if let Some(fb) = self.fallback {
            for k in keys {
                if let Some(v) = fb.get(*k) {
                    if !matches!(v, JsonVal::Null) {
                        return Some(v);
                    }
                }
            }
        }
        None
    }

    fn get_usize(&self, keys: &[&str], default: usize) -> usize {
        self.get(keys).and_then(JsonVal::as_usize).unwrap_or(default)
    }

    fn get_usize_opt(&self, keys: &[&str]) -> Option<usize> {
        self.get(keys).and_then(JsonVal::as_usize)
    }

    fn get_f64(&self, keys: &[&str], default: f64) -> f64 {
        self.get(keys)
            .and_then(JsonVal::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    }

    fn get_bool(&self, keys: &[&str], default: bool) -> bool {
        self.get(keys).and_then(JsonVal::as_bool).unwrap_or(default)
    }

    fn get_str(&self, keys: &[&str]) -> Option<&'a str> {
        self.get(keys).and_then(JsonVal::as_str)
    }

    fn get_rope_theta(&self, default: f64) -> f64 {
        if let Some(v) = self
            .get(&["rope_theta", "rotary_emb_base"])
            .and_then(JsonVal::as_f64)
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            return v;
        }
        if let Some(rp) = self.get(&["rope_parameters"]).and_then(JsonVal::as_obj) {
            if let Some(v) = rp
                .get("rope_theta")
                .and_then(JsonVal::as_f64)
                .filter(|v| v.is_finite() && *v >= 0.0)
            {
                return v;
            }
        }
        default
    }
}

fn require_positive(name: &str, val: usize) -> TranslateResult<usize> {
    if val == 0 {
        Err(TranslateError::InvalidArgument(format!(
            "HuggingFace config field `{name}` must be > 0"
        )))
    } else {
        Ok(val)
    }
}

fn require_positive_f64(name: &str, val: f64) -> TranslateResult<f64> {
    if !val.is_finite() || val <= 0.0 {
        Err(TranslateError::InvalidArgument(format!(
            "HuggingFace config field `{name}` must be finite and > 0 (got {val})"
        )))
    } else {
        Ok(val)
    }
}

fn validate_gqa(num_heads: usize, num_kv_heads: usize) -> TranslateResult<()> {
    if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads})"
        )));
    }
    Ok(())
}

fn compute_head_dim(cfg: &ConfigReader<'_>, hidden_size: usize, num_heads: usize) -> TranslateResult<usize> {
    if let Some(hd) = cfg.get_usize_opt(&["head_dim", "attention_head_dim"]) {
        return require_positive("head_dim", hd);
    }
    let derived = hidden_size / num_heads;
    require_positive("head_dim", derived.max(1))
}

fn make_node(
    id: impl Into<String>,
    op: GraphOp,
    inputs: Vec<String>,
    output_shape: Vec<i64>,
    output_dtype: CanonicalDType,
) -> IrNode {
    let mut n = IrNode::new(id, op, inputs);
    n.output_shape = output_shape;
    n.output_dtype = output_dtype;
    n
}

fn record_common_lm_meta(
    model: &mut SynopCanonicalModel,
    vocab_size: usize,
    hidden_size: usize,
    num_layers: usize,
    expanded_layers: usize,
    tie_word_embeddings: bool,
) {
    model
        .metadata
        .insert("vocab_size".to_owned(), vocab_size.to_string());
    model
        .metadata
        .insert("hidden_size".to_owned(), hidden_size.to_string());
    model
        .metadata
        .insert("num_hidden_layers".to_owned(), num_layers.to_string());
    model
        .metadata
        .insert("expanded_layers".to_owned(), expanded_layers.to_string());
    model.metadata.insert(
        "tie_word_embeddings".to_owned(),
        tie_word_embeddings.to_string(),
    );
}

// ============================================================================
// 1 & 3: Llama & Mistral
// ============================================================================

fn build_llama_or_mistral(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    family: HfFamily,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 32000))?;
    let hidden_size = require_positive("hidden_size", cfg.get_usize(&["hidden_size"], 4096))?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size"], hidden_size * 4),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers"], 32),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads"], 32),
    )?;
    let num_kv_heads = require_positive(
        "num_key_value_heads",
        cfg.get_usize(&["num_key_value_heads"], num_heads),
    )?;
    validate_gqa(num_heads, num_kv_heads)?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let rms_norm_eps = require_positive_f64(
        "rms_norm_eps",
        cfg.get_f64(&["rms_norm_eps"], 1e-5),
    )?;
    let rope_theta = cfg.get_rope_theta(10000.0);
    let attn_bias = cfg.get_bool(&["attention_bias"], false);
    let mlp_bias = cfg.get_bool(&["mlp_bias"], false);
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], false);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("rope_theta".to_owned(), format!("{rope_theta}"));
    model
        .metadata
        .insert("rms_norm_eps".to_owned(), format!("{rms_norm_eps}"));
    if family == HfFamily::Mistral {
        if let Some(sw) = cfg.get_usize_opt(&["sliding_window"]) {
            model
                .metadata
                .insert("sliding_window".to_owned(), sw.to_string());
        }
    }

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "model.embed_tokens",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "model.embed_tokens".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let use_fused_block = !attn_bias && !mlp_bias && head_dim * num_heads == hidden_size;
    let mut cur = "embed_out".to_owned();

    for i in 0..expanded {
        if use_fused_block {
            let lname = format!("model.layers.{i}");
            model.add_layer(
                lname.clone(),
                LayerKind::TransformerBlock {
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    intermediate_size,
                    rms_norm_eps,
                    rope_theta,
                    pre_norm: true,
                    swiglu: true,
                },
            );
            let out_id = format!("layer_{i}_out");
            model.add_node(make_node(
                out_id.clone(),
                GraphOp::CallLayer { layer_name: lname },
                vec![cur],
                hidden_shape.clone(),
                CanonicalDType::F32,
            ));
            cur = out_id;
        } else {
            cur = append_pre_norm_rmsnorm_block(
                model,
                i,
                cur,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                attn_bias,
                mlp_bias,
                true,
            );
        }
    }

    model.add_layer(
        "model.norm",
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "model.norm".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 2: Qwen2 / Qwen3
// ============================================================================

fn build_qwen(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    family: HfFamily,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 151936))?;
    let hidden_size = require_positive("hidden_size", cfg.get_usize(&["hidden_size"], 3584))?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size"], hidden_size * 4),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers"], 28),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads"], 28),
    )?;
    let num_kv_heads = require_positive(
        "num_key_value_heads",
        cfg.get_usize(&["num_key_value_heads"], num_heads),
    )?;
    validate_gqa(num_heads, num_kv_heads)?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let rms_norm_eps = require_positive_f64(
        "rms_norm_eps",
        cfg.get_f64(&["rms_norm_eps"], 1e-6),
    )?;
    let rope_theta = cfg.get_rope_theta(1_000_000.0);
    // Qwen2 uses QKV bias by default; Qwen3 removes QKV bias and adds QK-norm.
    let default_attn_bias = family == HfFamily::Qwen2;
    let attn_bias = cfg.get_bool(&["attention_bias"], default_attn_bias);
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], false);
    let num_experts = cfg.get_usize(&["num_experts", "num_local_experts"], 0);
    let top_k = cfg.get_usize(&["num_experts_per_tok"], 2);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("rope_theta".to_owned(), format!("{rope_theta}"));
    model
        .metadata
        .insert("rms_norm_eps".to_owned(), format!("{rms_norm_eps}"));
    model
        .metadata
        .insert("head_dim".to_owned(), head_dim.to_string());

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "model.embed_tokens",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "model.embed_tokens".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "embed_out".to_owned();
    for i in 0..expanded {
        if num_experts > 1 {
            let eff_top_k = top_k.clamp(1, num_experts);
            let moe_inter = cfg.get_usize(&["moe_intermediate_size"], intermediate_size);
            cur = append_moe_block(
                model,
                i,
                cur,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                moe_inter.max(1),
                num_experts,
                eff_top_k,
                rms_norm_eps,
                rope_theta,
                attn_bias,
                "mlp",
            );
        } else {
            cur = append_pre_norm_rmsnorm_block(
                model,
                i,
                cur,
                hidden_size,
                num_heads,
                num_kv_heads,
                head_dim,
                intermediate_size,
                rms_norm_eps,
                rope_theta,
                attn_bias,
                false,
                true,
            );
        }
    }

    model.add_layer(
        "model.norm",
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "model.norm".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 4: Gemma / Gemma2 / Gemma3
// ============================================================================

fn build_gemma(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    family: HfFamily,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 256000))?;
    let hidden_size = require_positive("hidden_size", cfg.get_usize(&["hidden_size"], 2304))?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size"], hidden_size * 4),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers"], 26),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads"], 8),
    )?;
    let num_kv_heads = require_positive(
        "num_key_value_heads",
        cfg.get_usize(&["num_key_value_heads"], num_heads),
    )?;
    validate_gqa(num_heads, num_kv_heads)?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let rms_norm_eps = require_positive_f64(
        "rms_norm_eps",
        cfg.get_f64(&["rms_norm_eps"], 1e-6),
    )?;
    let default_rope = if family == HfFamily::Gemma3 {
        1_000_000.0
    } else {
        10000.0
    };
    let rope_theta = cfg.get_rope_theta(default_rope);
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], true);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("rope_theta".to_owned(), format!("{rope_theta}"));
    model
        .metadata
        .insert("rms_norm_eps".to_owned(), format!("{rms_norm_eps}"));
    model
        .metadata
        .insert("head_dim".to_owned(), head_dim.to_string());
    if let Some(act) = cfg.get_str(&["hidden_activation", "hidden_act"]) {
        model
            .metadata
            .insert("hidden_activation".to_owned(), act.to_owned());
    }

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "model.embed_tokens",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "model.embed_tokens".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    // Gemma scales embeddings by sqrt(hidden_size)
    model.add_node(make_node(
        "embed_scaled",
        GraphOp::Scale {
            factor: (hidden_size as f64).sqrt(),
        },
        vec!["embed_out".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "embed_scaled".to_owned();
    for i in 0..expanded {
        // Gemma uses GeGLU (GeluMlp) + RMSNorm + explicit head_dim GQA
        cur = append_pre_norm_rmsnorm_block(
            model,
            i,
            cur,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            rms_norm_eps,
            rope_theta,
            false,
            false,
            false,
        );
    }

    model.add_layer(
        "model.norm",
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "model.norm".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 5: DeepSeek-V2 / DeepSeek-V3 (MLA + MoE)
// ============================================================================

fn build_deepseek(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 129280))?;
    let hidden_size = require_positive("hidden_size", cfg.get_usize(&["hidden_size"], 5120))?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["moe_intermediate_size", "intermediate_size"], hidden_size / 2),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers"], 32),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads"], 32),
    )?;
    let kv_lora_rank = require_positive(
        "kv_lora_rank",
        cfg.get_usize(&["kv_lora_rank"], (hidden_size / 4).max(1)),
    )?;
    let q_lora_rank = require_positive(
        "q_lora_rank",
        cfg.get_usize(&["q_lora_rank"], (hidden_size / 2).max(1)),
    )?;
    let rope_head_dim = require_positive(
        "qk_rope_head_dim",
        cfg.get_usize(&["qk_rope_head_dim"], 64),
    )?;
    let num_experts = require_positive(
        "num_local_experts",
        cfg.get_usize(&["num_local_experts", "n_routed_experts"], 8),
    )?;
    let top_k = cfg
        .get_usize(&["num_experts_per_tok"], 2)
        .clamp(1, num_experts);
    let rms_norm_eps = require_positive_f64(
        "rms_norm_eps",
        cfg.get_f64(&["rms_norm_eps"], 1e-6),
    )?;
    let rope_theta = cfg.get_rope_theta(10000.0);
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], false);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("kv_lora_rank".to_owned(), kv_lora_rank.to_string());
    model
        .metadata
        .insert("q_lora_rank".to_owned(), q_lora_rank.to_string());
    model
        .metadata
        .insert("qk_rope_head_dim".to_owned(), rope_head_dim.to_string());
    model
        .metadata
        .insert("num_local_experts".to_owned(), num_experts.to_string());
    model
        .metadata
        .insert("num_experts_per_tok".to_owned(), top_k.to_string());
    model
        .metadata
        .insert("rope_theta".to_owned(), format!("{rope_theta}"));

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "model.embed_tokens",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "model.embed_tokens".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "embed_out".to_owned();
    for i in 0..expanded {
        let ln1 = format!("model.layers.{i}.input_layernorm");
        let attn = format!("model.layers.{i}.self_attn");
        let ln2 = format!("model.layers.{i}.post_attention_layernorm");
        let moe = format!("model.layers.{i}.mlp");

        model.add_layer(
            ln1.clone(),
            LayerKind::RmsNorm {
                dim: hidden_size,
                eps: rms_norm_eps,
            },
        );
        model.add_layer(
            attn.clone(),
            LayerKind::MlaAttention {
                hidden_size,
                num_heads,
                kv_lora_rank,
                q_lora_rank,
                rope_head_dim,
            },
        );
        model.add_layer(
            ln2.clone(),
            LayerKind::RmsNorm {
                dim: hidden_size,
                eps: rms_norm_eps,
            },
        );
        model.add_layer(
            moe.clone(),
            LayerKind::MoeBlock {
                hidden_size,
                intermediate_size,
                num_experts,
                top_k,
            },
        );

        let n_ln1 = format!("layer_{i}_ln1");
        let n_attn = format!("layer_{i}_mla");
        let n_res1 = format!("layer_{i}_res1");
        let n_ln2 = format!("layer_{i}_ln2");
        let n_moe = format!("layer_{i}_moe");
        let n_res2 = format!("layer_{i}_out");

        model.add_node(make_node(
            n_ln1.clone(),
            GraphOp::CallLayer { layer_name: ln1 },
            vec![cur.clone()],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_attn.clone(),
            GraphOp::CallLayer { layer_name: attn },
            vec![n_ln1],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res1.clone(),
            GraphOp::ResidualAdd,
            vec![cur, n_attn],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ln2.clone(),
            GraphOp::CallLayer { layer_name: ln2 },
            vec![n_res1.clone()],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_moe.clone(),
            GraphOp::CallLayer { layer_name: moe },
            vec![n_ln2],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res2.clone(),
            GraphOp::ResidualAdd,
            vec![n_res1, n_moe],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        cur = n_res2;
    }

    model.add_layer(
        "model.norm",
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "model.norm".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 6: Mixtral (MHA + MoE)
// ============================================================================

fn build_mixtral(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 32000))?;
    let hidden_size = require_positive("hidden_size", cfg.get_usize(&["hidden_size"], 4096))?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size"], 14336),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers"], 32),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads"], 32),
    )?;
    let num_kv_heads = require_positive(
        "num_key_value_heads",
        cfg.get_usize(&["num_key_value_heads"], 8),
    )?;
    validate_gqa(num_heads, num_kv_heads)?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let num_experts = require_positive(
        "num_local_experts",
        cfg.get_usize(&["num_local_experts"], 8),
    )?;
    let top_k = cfg
        .get_usize(&["num_experts_per_tok"], 2)
        .clamp(1, num_experts);
    let rms_norm_eps = require_positive_f64(
        "rms_norm_eps",
        cfg.get_f64(&["rms_norm_eps"], 1e-5),
    )?;
    let rope_theta = cfg.get_rope_theta(1_000_000.0);
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], false);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("num_local_experts".to_owned(), num_experts.to_string());
    model
        .metadata
        .insert("num_experts_per_tok".to_owned(), top_k.to_string());
    model
        .metadata
        .insert("rope_theta".to_owned(), format!("{rope_theta}"));

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "model.embed_tokens",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "model.embed_tokens".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "embed_out".to_owned();
    for i in 0..expanded {
        cur = append_moe_block(
            model,
            i,
            cur,
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            intermediate_size,
            num_experts,
            top_k,
            rms_norm_eps,
            rope_theta,
            false,
            "block_sparse_moe",
        );
    }

    model.add_layer(
        "model.norm",
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "model.norm".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 7: Mamba / Mamba2 (SSM)
// ============================================================================

fn build_mamba(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 50280))?;
    let hidden_size = require_positive(
        "hidden_size",
        cfg.get_usize(&["hidden_size", "d_model"], 768),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers", "n_layer"], 24),
    )?;
    let state_size = require_positive(
        "state_size",
        cfg.get_usize(&["state_size", "d_state"], 16),
    )?;
    let conv_kernel = require_positive(
        "conv_kernel",
        cfg.get_usize(&["conv_kernel", "d_conv"], 4),
    )?;
    let rms_norm_eps = require_positive_f64(
        "rms_norm_eps",
        cfg.get_f64(&["layer_norm_epsilon", "rms_norm_eps"], 1e-5),
    )?;
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], true);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("state_size".to_owned(), state_size.to_string());
    model
        .metadata
        .insert("conv_kernel".to_owned(), conv_kernel.to_string());

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "backbone.embeddings",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "backbone.embeddings".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "embed_out".to_owned();
    for i in 0..expanded {
        let norm_name = format!("backbone.layers.{i}.norm");
        let mixer_name = format!("backbone.layers.{i}.mixer");
        model.add_layer(
            norm_name.clone(),
            LayerKind::RmsNorm {
                dim: hidden_size,
                eps: rms_norm_eps,
            },
        );
        model.add_layer(
            mixer_name.clone(),
            LayerKind::SsmMamba {
                hidden_size,
                state_size,
                conv_kernel,
            },
        );
        let n_norm = format!("layer_{i}_norm");
        let n_ssm = format!("layer_{i}_ssm");
        let n_out = format!("layer_{i}_out");
        model.add_node(make_node(
            n_norm.clone(),
            GraphOp::CallLayer {
                layer_name: norm_name,
            },
            vec![cur.clone()],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ssm.clone(),
            GraphOp::CallLayer {
                layer_name: mixer_name,
            },
            vec![n_norm],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_out.clone(),
            GraphOp::ResidualAdd,
            vec![cur, n_ssm],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        cur = n_out;
    }

    model.add_layer(
        "backbone.norm_f",
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "backbone.norm_f".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 8: GPT-2 / GPT-NeoX (LayerNorm + GeluMlp)
// ============================================================================

fn build_gpt(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    family: HfFamily,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let vocab_size = require_positive("vocab_size", cfg.get_usize(&["vocab_size"], 50257))?;
    let hidden_size = require_positive(
        "hidden_size",
        cfg.get_usize(&["hidden_size", "n_embd"], 768),
    )?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size", "n_inner"], hidden_size * 4),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers", "n_layer"], 12),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads", "n_head"], 12),
    )?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let layer_norm_eps = require_positive_f64(
        "layer_norm_epsilon",
        cfg.get_f64(&["layer_norm_epsilon", "layer_norm_eps"], 1e-5),
    )?;
    let rope_theta = if family == HfFamily::GptNeox {
        cfg.get_rope_theta(10000.0)
    } else {
        0.0
    };
    let tie_emb = cfg.get_bool(&["tie_word_embeddings"], family == HfFamily::Gpt2);
    let expanded = num_layers.min(max_expanded_layers);

    record_common_lm_meta(model, vocab_size, hidden_size, num_layers, expanded, tie_emb);
    model
        .metadata
        .insert("layer_norm_epsilon".to_owned(), format!("{layer_norm_eps}"));

    let hidden_shape = vec![1, -1, hidden_size as i64];
    let logits_shape = vec![1, -1, vocab_size as i64];

    model.add_input("input_ids", vec![1, -1], CanonicalDType::I64);
    model.add_layer(
        "transformer.wte",
        LayerKind::Embedding {
            vocab_size,
            embed_dim: hidden_size,
        },
    );
    model.add_node(make_node(
        "embed_out",
        GraphOp::CallLayer {
            layer_name: "transformer.wte".to_owned(),
        },
        vec!["input_ids".to_owned()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "embed_out".to_owned();
    for i in 0..expanded {
        let ln1 = format!("transformer.h.{i}.ln_1");
        let attn = format!("transformer.h.{i}.attn");
        let ln2 = format!("transformer.h.{i}.ln_2");
        let mlp = format!("transformer.h.{i}.mlp");

        model.add_layer(
            ln1.clone(),
            LayerKind::LayerNorm {
                dim: hidden_size,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            attn.clone(),
            LayerKind::MultiHeadAttention {
                hidden_size,
                num_heads,
                num_kv_heads: num_heads,
                head_dim,
                rope_theta,
                causal: true,
                bias: true,
            },
        );
        model.add_layer(
            ln2.clone(),
            LayerKind::LayerNorm {
                dim: hidden_size,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            mlp.clone(),
            LayerKind::GeluMlp {
                hidden_size,
                intermediate_size,
                bias: true,
            },
        );

        let n_ln1 = format!("layer_{i}_ln1");
        let n_attn = format!("layer_{i}_attn");
        let n_res1 = format!("layer_{i}_res1");
        let n_ln2 = format!("layer_{i}_ln2");
        let n_mlp = format!("layer_{i}_mlp");
        let n_res2 = format!("layer_{i}_out");

        model.add_node(make_node(
            n_ln1.clone(),
            GraphOp::CallLayer { layer_name: ln1 },
            vec![cur.clone()],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_attn.clone(),
            GraphOp::CallLayer { layer_name: attn },
            vec![n_ln1],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res1.clone(),
            GraphOp::ResidualAdd,
            vec![cur, n_attn],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ln2.clone(),
            GraphOp::CallLayer { layer_name: ln2 },
            vec![n_res1.clone()],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_mlp.clone(),
            GraphOp::CallLayer { layer_name: mlp },
            vec![n_ln2],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res2.clone(),
            GraphOp::ResidualAdd,
            vec![n_res1, n_mlp],
            hidden_shape.clone(),
            CanonicalDType::F32,
        ));
        cur = n_res2;
    }

    model.add_layer(
        "transformer.ln_f",
        LayerKind::LayerNorm {
            dim: hidden_size,
            eps: layer_norm_eps,
            elementwise_affine: true,
        },
    );
    model.add_node(make_node(
        "norm_out",
        GraphOp::CallLayer {
            layer_name: "transformer.ln_f".to_owned(),
        },
        vec![cur],
        hidden_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "lm_head",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: vocab_size,
            bias: false,
        },
    );
    model.add_node(make_node(
        "logits",
        GraphOp::CallLayer {
            layer_name: "lm_head".to_owned(),
        },
        vec!["norm_out".to_owned()],
        logits_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("logits", logits_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 9: ViT / DINOv2 / SigLIP (Conv2d patch embed + LayerNorm + MHA + GeluMlp)
// ============================================================================

fn build_vit_family(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let image_size = require_positive("image_size", cfg.get_usize(&["image_size"], 224))?;
    let patch_size = require_positive("patch_size", cfg.get_usize(&["patch_size"], 16))?;
    let num_channels = require_positive(
        "num_channels",
        cfg.get_usize(&["num_channels", "in_channels"], 3),
    )?;
    let hidden_size = require_positive("hidden_size", cfg.get_usize(&["hidden_size"], 768))?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size"], hidden_size * 4),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers"], 12),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads"], 12),
    )?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let layer_norm_eps = require_positive_f64(
        "layer_norm_epsilon",
        cfg.get_f64(&["layer_norm_eps", "layer_norm_epsilon"], 1e-6),
    )?;
    let expanded = num_layers.min(max_expanded_layers);
    let grid = (image_size / patch_size).max(1);
    let num_patches = grid * grid;

    model
        .metadata
        .insert("image_size".to_owned(), image_size.to_string());
    model
        .metadata
        .insert("patch_size".to_owned(), patch_size.to_string());
    model
        .metadata
        .insert("num_channels".to_owned(), num_channels.to_string());
    model
        .metadata
        .insert("hidden_size".to_owned(), hidden_size.to_string());
    model
        .metadata
        .insert("num_hidden_layers".to_owned(), num_layers.to_string());
    model
        .metadata
        .insert("expanded_layers".to_owned(), expanded.to_string());

    let seq_shape = vec![1, num_patches as i64, hidden_size as i64];

    model.add_input(
        "pixel_values",
        vec![1, num_channels as i64, image_size as i64, image_size as i64],
        CanonicalDType::F32,
    );

    model.add_layer(
        "embeddings.patch_embeddings",
        LayerKind::Conv2d {
            in_channels: num_channels,
            out_channels: hidden_size,
            kernel_h: patch_size,
            kernel_w: patch_size,
            stride_h: patch_size,
            stride_w: patch_size,
            pad_h: 0,
            pad_w: 0,
            bias: true,
        },
    );
    model.add_node(make_node(
        "patch_conv",
        GraphOp::CallLayer {
            layer_name: "embeddings.patch_embeddings".to_owned(),
        },
        vec!["pixel_values".to_owned()],
        vec![1, hidden_size as i64, grid as i64, grid as i64],
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        "patch_tokens",
        GraphOp::Reshape {
            shape: seq_shape.clone(),
        },
        vec!["patch_conv".to_owned()],
        seq_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "patch_tokens".to_owned();
    for i in 0..expanded {
        let ln1 = format!("encoder.layer.{i}.layernorm_before");
        let attn = format!("encoder.layer.{i}.attention");
        let ln2 = format!("encoder.layer.{i}.layernorm_after");
        let mlp = format!("encoder.layer.{i}.mlp");

        model.add_layer(
            ln1.clone(),
            LayerKind::LayerNorm {
                dim: hidden_size,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            attn.clone(),
            LayerKind::MultiHeadAttention {
                hidden_size,
                num_heads,
                num_kv_heads: num_heads,
                head_dim,
                rope_theta: 0.0,
                causal: false,
                bias: true,
            },
        );
        model.add_layer(
            ln2.clone(),
            LayerKind::LayerNorm {
                dim: hidden_size,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            mlp.clone(),
            LayerKind::GeluMlp {
                hidden_size,
                intermediate_size,
                bias: true,
            },
        );

        let n_ln1 = format!("layer_{i}_ln1");
        let n_attn = format!("layer_{i}_attn");
        let n_res1 = format!("layer_{i}_res1");
        let n_ln2 = format!("layer_{i}_ln2");
        let n_mlp = format!("layer_{i}_mlp");
        let n_res2 = format!("layer_{i}_out");

        model.add_node(make_node(
            n_ln1.clone(),
            GraphOp::CallLayer { layer_name: ln1 },
            vec![cur.clone()],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_attn.clone(),
            GraphOp::CallLayer { layer_name: attn },
            vec![n_ln1],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res1.clone(),
            GraphOp::ResidualAdd,
            vec![cur, n_attn],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ln2.clone(),
            GraphOp::CallLayer { layer_name: ln2 },
            vec![n_res1.clone()],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_mlp.clone(),
            GraphOp::CallLayer { layer_name: mlp },
            vec![n_ln2],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res2.clone(),
            GraphOp::ResidualAdd,
            vec![n_res1, n_mlp],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        cur = n_res2;
    }

    model.add_layer(
        "layernorm",
        LayerKind::LayerNorm {
            dim: hidden_size,
            eps: layer_norm_eps,
            elementwise_affine: true,
        },
    );
    model.add_node(make_node(
        "last_hidden_state",
        GraphOp::CallLayer {
            layer_name: "layernorm".to_owned(),
        },
        vec![cur],
        seq_shape.clone(),
        CanonicalDType::F32,
    ));

    if let Some(num_labels) = cfg.get_usize_opt(&["num_labels"]).filter(|&n| n > 0) {
        model.add_layer(
            "classifier",
            LayerKind::Linear {
                in_features: hidden_size,
                out_features: num_labels,
                bias: true,
            },
        );
        let logits_shape = vec![1, num_labels as i64];
        model.add_node(make_node(
            "logits",
            GraphOp::CallLayer {
                layer_name: "classifier".to_owned(),
            },
            vec!["last_hidden_state".to_owned()],
            logits_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_output("logits", logits_shape, CanonicalDType::F32);
    } else {
        model.add_output("last_hidden_state", seq_shape, CanonicalDType::F32);
    }
    Ok(())
}

// ============================================================================
// 10: Whisper (Audio Conv Stem + Encoder Blocks)
// ============================================================================

fn build_whisper(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let num_mel_bins = require_positive("num_mel_bins", cfg.get_usize(&["num_mel_bins"], 80))?;
    let d_model = require_positive(
        "d_model",
        cfg.get_usize(&["d_model", "hidden_size"], 512),
    )?;
    let num_layers = require_positive(
        "encoder_layers",
        cfg.get_usize(&["encoder_layers", "num_hidden_layers"], 6),
    )?;
    let num_heads = require_positive(
        "encoder_attention_heads",
        cfg.get_usize(&["encoder_attention_heads", "num_attention_heads"], 8),
    )?;
    let ffn_dim = require_positive(
        "encoder_ffn_dim",
        cfg.get_usize(&["encoder_ffn_dim", "intermediate_size"], d_model * 4),
    )?;
    let head_dim = compute_head_dim(cfg, d_model, num_heads)?;
    let layer_norm_eps = require_positive_f64(
        "layer_norm_epsilon",
        cfg.get_f64(&["layer_norm_epsilon", "layer_norm_eps"], 1e-5),
    )?;
    let expanded = num_layers.min(max_expanded_layers);

    model
        .metadata
        .insert("num_mel_bins".to_owned(), num_mel_bins.to_string());
    model
        .metadata
        .insert("d_model".to_owned(), d_model.to_string());
    model
        .metadata
        .insert("num_hidden_layers".to_owned(), num_layers.to_string());
    model
        .metadata
        .insert("expanded_layers".to_owned(), expanded.to_string());

    let seq_shape = vec![1, -1, d_model as i64];

    model.add_input(
        "input_features",
        vec![1, num_mel_bins as i64, 1, -1],
        CanonicalDType::F32,
    );

    model.add_layer(
        "encoder.conv1",
        LayerKind::Conv2d {
            in_channels: num_mel_bins,
            out_channels: d_model,
            kernel_h: 1,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 1,
            pad_h: 0,
            pad_w: 1,
            bias: true,
        },
    );
    model.add_layer(
        "encoder.conv2",
        LayerKind::Conv2d {
            in_channels: d_model,
            out_channels: d_model,
            kernel_h: 1,
            kernel_w: 3,
            stride_h: 1,
            stride_w: 2,
            pad_h: 0,
            pad_w: 1,
            bias: true,
        },
    );

    model.add_node(make_node(
        "conv1_out",
        GraphOp::CallLayer {
            layer_name: "encoder.conv1".to_owned(),
        },
        vec!["input_features".to_owned()],
        vec![1, d_model as i64, 1, -1],
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        "conv1_gelu",
        GraphOp::Gelu,
        vec!["conv1_out".to_owned()],
        vec![1, d_model as i64, 1, -1],
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        "conv2_out",
        GraphOp::CallLayer {
            layer_name: "encoder.conv2".to_owned(),
        },
        vec!["conv1_gelu".to_owned()],
        vec![1, d_model as i64, 1, -1],
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        "conv2_gelu",
        GraphOp::Gelu,
        vec!["conv2_out".to_owned()],
        vec![1, d_model as i64, 1, -1],
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        "audio_tokens",
        GraphOp::Reshape {
            shape: seq_shape.clone(),
        },
        vec!["conv2_gelu".to_owned()],
        seq_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "audio_tokens".to_owned();
    for i in 0..expanded {
        let ln1 = format!("encoder.layers.{i}.self_attn_layer_norm");
        let attn = format!("encoder.layers.{i}.self_attn");
        let ln2 = format!("encoder.layers.{i}.final_layer_norm");
        let mlp = format!("encoder.layers.{i}.mlp");

        model.add_layer(
            ln1.clone(),
            LayerKind::LayerNorm {
                dim: d_model,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            attn.clone(),
            LayerKind::MultiHeadAttention {
                hidden_size: d_model,
                num_heads,
                num_kv_heads: num_heads,
                head_dim,
                rope_theta: 0.0,
                causal: false,
                bias: true,
            },
        );
        model.add_layer(
            ln2.clone(),
            LayerKind::LayerNorm {
                dim: d_model,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            mlp.clone(),
            LayerKind::GeluMlp {
                hidden_size: d_model,
                intermediate_size: ffn_dim,
                bias: true,
            },
        );

        let n_ln1 = format!("enc_{i}_ln1");
        let n_attn = format!("enc_{i}_attn");
        let n_res1 = format!("enc_{i}_res1");
        let n_ln2 = format!("enc_{i}_ln2");
        let n_mlp = format!("enc_{i}_mlp");
        let n_res2 = format!("enc_{i}_out");

        model.add_node(make_node(
            n_ln1.clone(),
            GraphOp::CallLayer { layer_name: ln1 },
            vec![cur.clone()],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_attn.clone(),
            GraphOp::CallLayer { layer_name: attn },
            vec![n_ln1],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res1.clone(),
            GraphOp::ResidualAdd,
            vec![cur, n_attn],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ln2.clone(),
            GraphOp::CallLayer { layer_name: ln2 },
            vec![n_res1.clone()],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_mlp.clone(),
            GraphOp::CallLayer { layer_name: mlp },
            vec![n_ln2],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res2.clone(),
            GraphOp::ResidualAdd,
            vec![n_res1, n_mlp],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        cur = n_res2;
    }

    model.add_layer(
        "encoder.layer_norm",
        LayerKind::LayerNorm {
            dim: d_model,
            eps: layer_norm_eps,
            elementwise_affine: true,
        },
    );
    model.add_node(make_node(
        "encoder_hidden_states",
        GraphOp::CallLayer {
            layer_name: "encoder.layer_norm".to_owned(),
        },
        vec![cur],
        seq_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("encoder_hidden_states", seq_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// 11: DiT / Flux (Diffusion Transformer)
// ============================================================================

fn build_dit_or_flux(
    model: &mut SynopCanonicalModel,
    cfg: &ConfigReader<'_>,
    family: HfFamily,
    max_expanded_layers: usize,
) -> TranslateResult<()> {
    let default_channels = if family == HfFamily::Flux { 64 } else { 4 };
    let default_patch = if family == HfFamily::Flux { 1 } else { 2 };
    let default_heads = if family == HfFamily::Flux { 24 } else { 16 };

    let in_channels = require_positive(
        "in_channels",
        cfg.get_usize(&["in_channels", "num_channels"], default_channels),
    )?;
    let patch_size = require_positive(
        "patch_size",
        cfg.get_usize(&["patch_size"], default_patch),
    )?;
    let sample_size = require_positive(
        "image_size",
        cfg.get_usize(&["sample_size", "image_size"], 32),
    )?;
    let num_heads = require_positive(
        "num_attention_heads",
        cfg.get_usize(&["num_attention_heads", "num_heads"], default_heads),
    )?;
    let derived_hidden = cfg
        .get_usize_opt(&["attention_head_dim"])
        .map(|hd| hd * num_heads)
        .unwrap_or(1152);
    let hidden_size = require_positive(
        "hidden_size",
        cfg.get_usize(&["hidden_size", "d_model"], derived_hidden),
    )?;
    let head_dim = compute_head_dim(cfg, hidden_size, num_heads)?;
    let intermediate_size = require_positive(
        "intermediate_size",
        cfg.get_usize(&["intermediate_size"], hidden_size * 4),
    )?;
    let num_layers = require_positive(
        "num_hidden_layers",
        cfg.get_usize(&["num_hidden_layers", "num_layers", "depth"], 12),
    )?;
    let layer_norm_eps = require_positive_f64(
        "layer_norm_epsilon",
        cfg.get_f64(&["layer_norm_epsilon", "layer_norm_eps"], 1e-6),
    )?;
    let rope_theta = if family == HfFamily::Flux {
        cfg.get_rope_theta(10000.0)
    } else {
        cfg.get_rope_theta(0.0)
    };
    let expanded = num_layers.min(max_expanded_layers);
    let grid = (sample_size / patch_size).max(1);
    let num_patches = grid * grid;
    let out_dim = patch_size * patch_size * in_channels;

    model
        .metadata
        .insert("in_channels".to_owned(), in_channels.to_string());
    model
        .metadata
        .insert("patch_size".to_owned(), patch_size.to_string());
    model
        .metadata
        .insert("sample_size".to_owned(), sample_size.to_string());
    model
        .metadata
        .insert("hidden_size".to_owned(), hidden_size.to_string());
    model
        .metadata
        .insert("num_hidden_layers".to_owned(), num_layers.to_string());
    model
        .metadata
        .insert("expanded_layers".to_owned(), expanded.to_string());

    let seq_shape = vec![1, num_patches as i64, hidden_size as i64];
    let out_shape = vec![1, num_patches as i64, out_dim as i64];

    model.add_input(
        "latents",
        vec![1, in_channels as i64, sample_size as i64, sample_size as i64],
        CanonicalDType::F32,
    );

    model.add_layer(
        "patch_embed",
        LayerKind::Conv2d {
            in_channels,
            out_channels: hidden_size,
            kernel_h: patch_size,
            kernel_w: patch_size,
            stride_h: patch_size,
            stride_w: patch_size,
            pad_h: 0,
            pad_w: 0,
            bias: true,
        },
    );
    model.add_node(make_node(
        "patch_conv",
        GraphOp::CallLayer {
            layer_name: "patch_embed".to_owned(),
        },
        vec!["latents".to_owned()],
        vec![1, hidden_size as i64, grid as i64, grid as i64],
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        "patch_tokens",
        GraphOp::Reshape {
            shape: seq_shape.clone(),
        },
        vec!["patch_conv".to_owned()],
        seq_shape.clone(),
        CanonicalDType::F32,
    ));

    let mut cur = "patch_tokens".to_owned();
    for i in 0..expanded {
        let ln1 = format!("transformer_blocks.{i}.norm1");
        let attn = format!("transformer_blocks.{i}.attn");
        let ln2 = format!("transformer_blocks.{i}.norm2");
        let ff = format!("transformer_blocks.{i}.ff");

        model.add_layer(
            ln1.clone(),
            LayerKind::LayerNorm {
                dim: hidden_size,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            attn.clone(),
            LayerKind::MultiHeadAttention {
                hidden_size,
                num_heads,
                num_kv_heads: num_heads,
                head_dim,
                rope_theta,
                causal: false,
                bias: true,
            },
        );
        model.add_layer(
            ln2.clone(),
            LayerKind::LayerNorm {
                dim: hidden_size,
                eps: layer_norm_eps,
                elementwise_affine: true,
            },
        );
        model.add_layer(
            ff.clone(),
            LayerKind::GeluMlp {
                hidden_size,
                intermediate_size,
                bias: true,
            },
        );

        let n_ln1 = format!("dit_{i}_ln1");
        let n_attn = format!("dit_{i}_attn");
        let n_res1 = format!("dit_{i}_res1");
        let n_ln2 = format!("dit_{i}_ln2");
        let n_ff = format!("dit_{i}_ff");
        let n_res2 = format!("dit_{i}_out");

        model.add_node(make_node(
            n_ln1.clone(),
            GraphOp::CallLayer { layer_name: ln1 },
            vec![cur.clone()],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_attn.clone(),
            GraphOp::CallLayer { layer_name: attn },
            vec![n_ln1],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res1.clone(),
            GraphOp::ResidualAdd,
            vec![cur, n_attn],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ln2.clone(),
            GraphOp::CallLayer { layer_name: ln2 },
            vec![n_res1.clone()],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_ff.clone(),
            GraphOp::CallLayer { layer_name: ff },
            vec![n_ln2],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        model.add_node(make_node(
            n_res2.clone(),
            GraphOp::ResidualAdd,
            vec![n_res1, n_ff],
            seq_shape.clone(),
            CanonicalDType::F32,
        ));
        cur = n_res2;
    }

    model.add_layer(
        "norm_out",
        LayerKind::LayerNorm {
            dim: hidden_size,
            eps: layer_norm_eps,
            elementwise_affine: true,
        },
    );
    model.add_node(make_node(
        "final_norm_out",
        GraphOp::CallLayer {
            layer_name: "norm_out".to_owned(),
        },
        vec![cur],
        seq_shape,
        CanonicalDType::F32,
    ));

    model.add_layer(
        "proj_out",
        LayerKind::Linear {
            in_features: hidden_size,
            out_features: out_dim,
            bias: true,
        },
    );
    model.add_node(make_node(
        "noise_pred",
        GraphOp::CallLayer {
            layer_name: "proj_out".to_owned(),
        },
        vec!["final_norm_out".to_owned()],
        out_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_output("noise_pred", out_shape, CanonicalDType::F32);
    Ok(())
}

// ============================================================================
// Shared Pre-Norm Decoder Block Builders
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn append_pre_norm_rmsnorm_block(
    model: &mut SynopCanonicalModel,
    layer_idx: usize,
    input_id: String,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    attn_bias: bool,
    mlp_bias: bool,
    swiglu: bool,
) -> String {
    let hidden_shape = vec![1, -1, hidden_size as i64];
    let ln1 = format!("model.layers.{layer_idx}.input_layernorm");
    let attn = format!("model.layers.{layer_idx}.self_attn");
    let ln2 = format!("model.layers.{layer_idx}.post_attention_layernorm");
    let mlp = format!("model.layers.{layer_idx}.mlp");

    model.add_layer(
        ln1.clone(),
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_layer(
        attn.clone(),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal: true,
            bias: attn_bias,
        },
    );
    model.add_layer(
        ln2.clone(),
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    if swiglu {
        model.add_layer(
            mlp.clone(),
            LayerKind::SwiGluMlp {
                hidden_size,
                intermediate_size,
                bias: mlp_bias,
            },
        );
    } else {
        model.add_layer(
            mlp.clone(),
            LayerKind::GeluMlp {
                hidden_size,
                intermediate_size,
                bias: mlp_bias,
            },
        );
    }

    let n_ln1 = format!("layer_{layer_idx}_ln1");
    let n_attn = format!("layer_{layer_idx}_attn");
    let n_res1 = format!("layer_{layer_idx}_res1");
    let n_ln2 = format!("layer_{layer_idx}_ln2");
    let n_mlp = format!("layer_{layer_idx}_mlp");
    let n_res2 = format!("layer_{layer_idx}_out");

    model.add_node(make_node(
        n_ln1.clone(),
        GraphOp::CallLayer { layer_name: ln1 },
        vec![input_id.clone()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_attn.clone(),
        GraphOp::CallLayer { layer_name: attn },
        vec![n_ln1],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_res1.clone(),
        GraphOp::ResidualAdd,
        vec![input_id, n_attn],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_ln2.clone(),
        GraphOp::CallLayer { layer_name: ln2 },
        vec![n_res1.clone()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_mlp.clone(),
        GraphOp::CallLayer { layer_name: mlp },
        vec![n_ln2],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_res2.clone(),
        GraphOp::ResidualAdd,
        vec![n_res1, n_mlp],
        hidden_shape,
        CanonicalDType::F32,
    ));
    n_res2
}

#[allow(clippy::too_many_arguments)]
fn append_moe_block(
    model: &mut SynopCanonicalModel,
    layer_idx: usize,
    input_id: String,
    hidden_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    intermediate_size: usize,
    num_experts: usize,
    top_k: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    attn_bias: bool,
    moe_suffix: &str,
) -> String {
    let hidden_shape = vec![1, -1, hidden_size as i64];
    let ln1 = format!("model.layers.{layer_idx}.input_layernorm");
    let attn = format!("model.layers.{layer_idx}.self_attn");
    let ln2 = format!("model.layers.{layer_idx}.post_attention_layernorm");
    let moe = format!("model.layers.{layer_idx}.{moe_suffix}");

    model.add_layer(
        ln1.clone(),
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_layer(
        attn.clone(),
        LayerKind::MultiHeadAttention {
            hidden_size,
            num_heads,
            num_kv_heads,
            head_dim,
            rope_theta,
            causal: true,
            bias: attn_bias,
        },
    );
    model.add_layer(
        ln2.clone(),
        LayerKind::RmsNorm {
            dim: hidden_size,
            eps: rms_norm_eps,
        },
    );
    model.add_layer(
        moe.clone(),
        LayerKind::MoeBlock {
            hidden_size,
            intermediate_size,
            num_experts,
            top_k,
        },
    );

    let n_ln1 = format!("layer_{layer_idx}_ln1");
    let n_attn = format!("layer_{layer_idx}_attn");
    let n_res1 = format!("layer_{layer_idx}_res1");
    let n_ln2 = format!("layer_{layer_idx}_ln2");
    let n_moe = format!("layer_{layer_idx}_moe");
    let n_res2 = format!("layer_{layer_idx}_out");

    model.add_node(make_node(
        n_ln1.clone(),
        GraphOp::CallLayer { layer_name: ln1 },
        vec![input_id.clone()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_attn.clone(),
        GraphOp::CallLayer { layer_name: attn },
        vec![n_ln1],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_res1.clone(),
        GraphOp::ResidualAdd,
        vec![input_id, n_attn],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_ln2.clone(),
        GraphOp::CallLayer { layer_name: ln2 },
        vec![n_res1.clone()],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_moe.clone(),
        GraphOp::CallLayer { layer_name: moe },
        vec![n_ln2],
        hidden_shape.clone(),
        CanonicalDType::F32,
    ));
    model.add_node(make_node(
        n_res2.clone(),
        GraphOp::ResidualAdd,
        vec![n_res1, n_moe],
        hidden_shape,
        CanonicalDType::F32,
    ));
    n_res2
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ir::ParamRole;
    use crate::verifier::DialectVerifier;

    fn ingest_and_verify(json: &str, name_override: Option<&str>) -> SynopCanonicalModel {
        let mut model = ingest_hf_config_json(json, name_override).expect("HF ingest must succeed");
        let report = DialectVerifier::purify_and_verify(&mut model).expect("verify ok");
        assert!(
            report.passed,
            "model `{}` failed DialectVerifier: {:?}",
            model.name, report.inspect_report.findings
        );
        assert_eq!(report.custom_op_count, 0);
        assert!((report.coverage_pct - 100.0).abs() < 1e-9);
        assert!(!model.inputs.is_empty());
        assert!(!model.outputs.is_empty());
        assert!(!model.layers.is_empty());
        assert!(!model.nodes.is_empty());
        assert!(!model.params.is_empty());
        assert_eq!(model.source_dialect, FrameworkDialect::HuggingFace);
        model
    }

    #[test]
    fn test_family_01_llama() {
        let cfg = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 128256,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 4,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "rms_norm_eps": 1e-5,
            "rope_theta": 500000.0,
            "tie_word_embeddings": false
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.name, "LlamaForCausalLM");
        assert_eq!(m.architecture_family, "llama");
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::TransformerBlock { swiglu: true, .. })));
    }

    #[test]
    fn test_family_02_qwen2_and_qwen3() {
        let cfg_q2 = r#"{
            "model_type": "qwen2",
            "architectures": ["Qwen2ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 1536,
            "intermediate_size": 8960,
            "num_hidden_layers": 2,
            "num_attention_heads": 12,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0,
            "tie_word_embeddings": true
        }"#;
        let m2 = ingest_and_verify(cfg_q2, Some("Qwen2Custom"));
        assert_eq!(m2.name, "Qwen2Custom");
        assert_eq!(m2.architecture_family, "qwen2");
        assert!(m2
            .params
            .iter()
            .any(|p| p.name == "lm_head.weight" && p.role == ParamRole::TiedAlias));

        let cfg_q3 = r#"{
            "model_type": "qwen3",
            "architectures": ["Qwen3ForCausalLM"],
            "vocab_size": 151936,
            "hidden_size": 1024,
            "intermediate_size": 3072,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "rms_norm_eps": 1e-6,
            "rope_theta": 1000000.0
        }"#;
        let m3 = ingest_and_verify(cfg_q3, None);
        assert_eq!(m3.architecture_family, "qwen3");
        assert!(m3.layers.iter().any(|l| matches!(
            l.kind,
            LayerKind::MultiHeadAttention {
                head_dim: 128,
                bias: false,
                ..
            }
        )));
    }

    #[test]
    fn test_family_03_mistral() {
        let cfg = r#"{
            "model_type": "mistral",
            "architectures": ["MistralForCausalLM"],
            "vocab_size": 32000,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 3,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "sliding_window": 4096,
            "rms_norm_eps": 1e-5,
            "rope_theta": 10000.0
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "mistral");
        assert_eq!(m.metadata.get("sliding_window").map(String::as_str), Some("4096"));
    }

    #[test]
    fn test_family_04_gemma_gemma2_gemma3() {
        let cfg = r#"{
            "model_type": "gemma2",
            "architectures": ["Gemma2ForCausalLM"],
            "vocab_size": 256000,
            "hidden_size": 2304,
            "intermediate_size": 9216,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "head_dim": 256,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "gemma2");
        assert!(m.layers.iter().any(|l| matches!(
            l.kind,
            LayerKind::MultiHeadAttention { head_dim: 256, .. }
        )));

        // Gemma3 with nested `text_config`
        let cfg_g3 = r#"{
            "model_type": "gemma3",
            "architectures": ["Gemma3ForConditionalGeneration"],
            "text_config": {
                "vocab_size": 262208,
                "hidden_size": 1152,
                "intermediate_size": 6912,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 1,
                "head_dim": 256
            }
        }"#;
        let m3 = ingest_and_verify(cfg_g3, None);
        assert_eq!(m3.architecture_family, "gemma3");
    }

    #[test]
    fn test_family_05_deepseek_v2_and_v3() {
        let cfg = r#"{
            "model_type": "deepseek_v3",
            "architectures": ["DeepseekV3ForCausalLM"],
            "vocab_size": 129280,
            "hidden_size": 2048,
            "intermediate_size": 1024,
            "num_hidden_layers": 2,
            "num_attention_heads": 16,
            "kv_lora_rank": 512,
            "q_lora_rank": 1536,
            "qk_rope_head_dim": 64,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-6
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "deepseek_v3");
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::MlaAttention { kv_lora_rank: 512, q_lora_rank: 1536, rope_head_dim: 64, .. })));
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::MoeBlock { num_experts: 8, top_k: 2, .. })));
    }

    #[test]
    fn test_family_06_mixtral() {
        let cfg = r#"{
            "model_type": "mixtral",
            "architectures": ["MixtralForCausalLM"],
            "vocab_size": 32000,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_hidden_layers": 2,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "num_local_experts": 8,
            "num_experts_per_tok": 2,
            "rms_norm_eps": 1e-5,
            "rope_theta": 1000000.0
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "mixtral");
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::MultiHeadAttention { num_kv_heads: 8, .. })));
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::MoeBlock { num_experts: 8, top_k: 2, .. })));
    }

    #[test]
    fn test_family_07_mamba_and_mamba2() {
        let cfg = r#"{
            "model_type": "mamba2",
            "architectures": ["Mamba2ForCausalLM"],
            "vocab_size": 50288,
            "hidden_size": 768,
            "num_hidden_layers": 4,
            "state_size": 128,
            "conv_kernel": 4
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "mamba2");
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::SsmMamba { state_size: 128, conv_kernel: 4, .. })));
    }

    #[test]
    fn test_family_08_gpt2_and_gpt_neox() {
        let cfg = r#"{
            "model_type": "gpt2",
            "architectures": ["GPT2LMHeadModel"],
            "vocab_size": 50257,
            "n_embd": 768,
            "n_layer": 2,
            "n_head": 12,
            "layer_norm_epsilon": 1e-5
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "gpt2");
        assert!(m.layers.iter().any(|l| matches!(l.kind, LayerKind::LayerNorm { .. })));
        assert!(m.layers.iter().any(|l| matches!(l.kind, LayerKind::GeluMlp { .. })));

        let cfg_neox = r#"{
            "model_type": "gpt_neox",
            "architectures": ["GPTNeoXForCausalLM"],
            "vocab_size": 50432,
            "hidden_size": 512,
            "intermediate_size": 2048,
            "num_hidden_layers": 2,
            "num_attention_heads": 8,
            "layer_norm_epsilon": 1e-5
        }"#;
        let mn = ingest_and_verify(cfg_neox, None);
        assert_eq!(mn.architecture_family, "gpt_neox");
    }

    #[test]
    fn test_family_09_vit_dinov2_siglip() {
        let cfg_vit = r#"{
            "model_type": "vit",
            "architectures": ["ViTForImageClassification"],
            "image_size": 224,
            "patch_size": 16,
            "num_channels": 3,
            "hidden_size": 768,
            "intermediate_size": 3072,
            "num_hidden_layers": 2,
            "num_attention_heads": 12,
            "num_labels": 1000
        }"#;
        let m_vit = ingest_and_verify(cfg_vit, None);
        assert_eq!(m_vit.architecture_family, "vit");
        assert!(m_vit.layers.iter().any(|l| matches!(
            l.kind,
            LayerKind::Conv2d {
                in_channels: 3,
                out_channels: 768,
                kernel_h: 16,
                stride_h: 16,
                ..
            }
        )));
        assert_eq!(m_vit.outputs[0].name, "logits");

        let cfg_siglip = r#"{
            "model_type": "siglip",
            "architectures": ["SiglipModel"],
            "vision_config": {
                "image_size": 384,
                "patch_size": 14,
                "num_channels": 3,
                "hidden_size": 1152,
                "intermediate_size": 4304,
                "num_hidden_layers": 2,
                "num_attention_heads": 16
            }
        }"#;
        let m_sig = ingest_and_verify(cfg_siglip, None);
        assert_eq!(m_sig.architecture_family, "siglip");
    }

    #[test]
    fn test_family_10_whisper() {
        let cfg = r#"{
            "model_type": "whisper",
            "architectures": ["WhisperForConditionalGeneration"],
            "num_mel_bins": 80,
            "d_model": 512,
            "encoder_layers": 2,
            "encoder_attention_heads": 8,
            "encoder_ffn_dim": 2048
        }"#;
        let m = ingest_and_verify(cfg, None);
        assert_eq!(m.architecture_family, "whisper");
        assert_eq!(m.inputs[0].name, "input_features");
        assert!(m
            .layers
            .iter()
            .any(|l| matches!(l.kind, LayerKind::Conv2d { in_channels: 80, out_channels: 512, .. })));
    }

    #[test]
    fn test_family_11_dit_and_flux() {
        let cfg_dit = r#"{
            "model_type": "dit",
            "architectures": ["DiTTransformer2DModel"],
            "in_channels": 4,
            "patch_size": 2,
            "sample_size": 32,
            "hidden_size": 1152,
            "num_attention_heads": 16,
            "num_hidden_layers": 2
        }"#;
        let m_dit = ingest_and_verify(cfg_dit, None);
        assert_eq!(m_dit.architecture_family, "dit");
        assert_eq!(m_dit.outputs[0].name, "noise_pred");

        let cfg_flux = r#"{
            "model_type": "flux",
            "architectures": ["FluxTransformer2DModel"],
            "in_channels": 64,
            "patch_size": 1,
            "sample_size": 16,
            "num_attention_heads": 8,
            "attention_head_dim": 64,
            "num_layers": 2
        }"#;
        let m_flux = ingest_and_verify(cfg_flux, None);
        assert_eq!(m_flux.architecture_family, "flux");
    }

    #[test]
    fn test_layer_expansion_cap_and_roundtrip_json() {
        let cfg = r#"{
            "model_type": "llama",
            "vocab_size": 32000,
            "hidden_size": 512,
            "intermediate_size": 1024,
            "num_hidden_layers": 80,
            "num_attention_heads": 8,
            "num_key_value_heads": 4
        }"#;
        let m_default = ingest_hf_config_json(cfg, None).expect("ingest ok");
        assert_eq!(
            m_default.metadata.get("num_hidden_layers").map(String::as_str),
            Some("80")
        );
        assert_eq!(
            m_default.metadata.get("expanded_layers").map(String::as_str),
            Some("64")
        );

        let m_capped = ingest_hf_config_json_with_max_layers(cfg, Some("TinyLlama"), 4)
            .expect("capped ingest ok");
        assert_eq!(
            m_capped.metadata.get("expanded_layers").map(String::as_str),
            Some("4")
        );

        // Verify strict JSON roundtrip preserves the model cleanly
        let json = m_capped.to_json();
        let mut reloaded = SynopCanonicalModel::from_json(&json).expect("roundtrip parse ok");
        let report = DialectVerifier::purify_and_verify(&mut reloaded).expect("verify ok");
        assert!(report.passed);
        assert_eq!(reloaded.layers.len(), m_capped.layers.len());
    }

    #[test]
    fn test_unsupported_model_type_returns_error() {
        let cfg = r#"{"model_type": "totally_unknown_arch_xyz", "hidden_size": 128}"#;
        let err = ingest_hf_config_json(cfg, None).expect_err("must fail");
        assert!(matches!(err, TranslateError::UnsupportedDialect(_)));
    }
}
