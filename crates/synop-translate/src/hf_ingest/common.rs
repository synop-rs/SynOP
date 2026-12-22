use std::collections::BTreeMap;

use crate::ir::{
    CanonicalDType, GraphOp, IrNode, JsonVal, LayerKind, SynopCanonicalModel, TranslateError,
    TranslateResult,
};

// ============================================================================
// Architecture Family Classification & Config Reader Helpers
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum HfFamily {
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
    pub(super) fn canonical_name(self) -> &'static str {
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

    pub(super) fn default_model_name(self) -> &'static str {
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

pub(super) fn classify_family(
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

pub(super) struct ConfigReader<'a> {
    pub(super) primary: &'a BTreeMap<String, JsonVal>,
    pub(super) fallback: Option<&'a BTreeMap<String, JsonVal>>,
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

    pub(super) fn get_usize(&self, keys: &[&str], default: usize) -> usize {
        self.get(keys).and_then(JsonVal::as_usize).unwrap_or(default)
    }

    pub(super) fn get_usize_opt(&self, keys: &[&str]) -> Option<usize> {
        self.get(keys).and_then(JsonVal::as_usize)
    }

    pub(super) fn get_f64(&self, keys: &[&str], default: f64) -> f64 {
        self.get(keys)
            .and_then(JsonVal::as_f64)
            .filter(|v| v.is_finite())
            .unwrap_or(default)
    }

    pub(super) fn get_bool(&self, keys: &[&str], default: bool) -> bool {
        self.get(keys).and_then(JsonVal::as_bool).unwrap_or(default)
    }

    pub(super) fn get_str(&self, keys: &[&str]) -> Option<&'a str> {
        self.get(keys).and_then(JsonVal::as_str)
    }

    pub(super) fn get_rope_theta(&self, default: f64) -> f64 {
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

pub(super) fn require_positive(name: &str, val: usize) -> TranslateResult<usize> {
    if val == 0 {
        Err(TranslateError::InvalidArgument(format!(
            "HuggingFace config field `{name}` must be > 0"
        )))
    } else {
        Ok(val)
    }
}

pub(super) fn require_positive_f64(name: &str, val: f64) -> TranslateResult<f64> {
    if !val.is_finite() || val <= 0.0 {
        Err(TranslateError::InvalidArgument(format!(
            "HuggingFace config field `{name}` must be finite and > 0 (got {val})"
        )))
    } else {
        Ok(val)
    }
}

pub(super) fn validate_gqa(num_heads: usize, num_kv_heads: usize) -> TranslateResult<()> {
    if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
        return Err(TranslateError::InvalidArgument(format!(
            "num_attention_heads ({num_heads}) must be divisible by num_key_value_heads ({num_kv_heads})"
        )));
    }
    Ok(())
}

pub(super) fn compute_head_dim(cfg: &ConfigReader<'_>, hidden_size: usize, num_heads: usize) -> TranslateResult<usize> {
    if let Some(hd) = cfg.get_usize_opt(&["head_dim", "attention_head_dim"]) {
        return require_positive("head_dim", hd);
    }
    let derived = hidden_size / num_heads;
    require_positive("head_dim", derived.max(1))
}

pub(super) fn make_node(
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

pub(super) fn record_common_lm_meta(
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
// Shared Pre-Norm Decoder Block Builders
// ============================================================================

#[allow(clippy::too_many_arguments)]
pub(super) fn append_pre_norm_rmsnorm_block(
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
pub(super) fn append_moe_block(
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
