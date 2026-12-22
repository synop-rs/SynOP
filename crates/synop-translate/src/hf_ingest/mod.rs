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

mod common;
mod dense_lm;
mod moe_ssm;
mod vision_audio_diffusion;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use crate::ir::{
    parse_json, FrameworkDialect, JsonVal, SynopCanonicalModel, TranslateError,
    TranslateResult,
};

use self::common::{classify_family, ConfigReader, HfFamily};
use self::dense_lm::{build_gemma, build_gpt, build_llama_or_mistral, build_qwen};
use self::moe_ssm::{build_deepseek, build_mamba, build_mixtral};
use self::vision_audio_diffusion::{build_dit_or_flux, build_vit_family, build_whisper};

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
