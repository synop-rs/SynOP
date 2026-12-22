use core::fmt::Write as _;
use std::collections::BTreeMap;

use crate::ir::{
    json_f64, json_str, FrameworkDialect, LayerKind, SynopCanonicalModel, TranslateResult,
};

use super::helpers::{
    find_tied_embedding_and_head, fmt_f64, py_bool, py_signature_args, py_str, sanitize_ident,
    EmitPlan,
};
use super::pytorch::{emit_pytorch_forward_body, emit_pytorch_helpers, pytorch_layer_init};
use super::EmittedArtifact;

// ============================================================================
// Target 4: HuggingFace (`PretrainedConfig` + `PreTrainedModel` + `config.json`)
// ============================================================================

struct HfSummary {
    model_type: String,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    rms_norm_eps: f64,
    rope_theta: f64,
    tie_word_embeddings: bool,
}

impl HfSummary {
    fn extract(model: &SynopCanonicalModel) -> Self {
        let meta_usize = |key: &str| -> Option<usize> {
            model.metadata.get(key).and_then(|v| v.parse::<usize>().ok())
        };
        let meta_f64 = |key: &str| -> Option<f64> {
            model.metadata.get(key).and_then(|v| v.parse::<f64>().ok())
        };

        let mut vocab_size = meta_usize("vocab_size").unwrap_or(0);
        let mut hidden_size = meta_usize("hidden_size").unwrap_or(0);
        let mut intermediate_size = meta_usize("intermediate_size").unwrap_or(0);
        let mut num_attention_heads = meta_usize("num_attention_heads").unwrap_or(0);
        let mut num_key_value_heads = meta_usize("num_key_value_heads").unwrap_or(0);
        let mut rms_norm_eps = meta_f64("rms_norm_eps").unwrap_or(1e-6);
        let mut rope_theta = meta_f64("rope_theta").unwrap_or(10000.0);
        let mut transformer_blocks = 0usize;
        let mut mha_blocks = 0usize;

        for layer in &model.layers {
            match &layer.kind {
                LayerKind::Embedding {
                    vocab_size: vs,
                    embed_dim,
                } => {
                    if vocab_size == 0 {
                        vocab_size = *vs;
                    }
                    if hidden_size == 0 {
                        hidden_size = *embed_dim;
                    }
                }
                LayerKind::TransformerBlock {
                    hidden_size: hs,
                    num_heads,
                    num_kv_heads,
                    intermediate_size: is,
                    rms_norm_eps: eps,
                    rope_theta: rt,
                    ..
                } => {
                    transformer_blocks += 1;
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if intermediate_size == 0 {
                        intermediate_size = *is;
                    }
                    if num_attention_heads == 0 {
                        num_attention_heads = *num_heads;
                    }
                    if num_key_value_heads == 0 {
                        num_key_value_heads = *num_kv_heads;
                    }
                    rms_norm_eps = *eps;
                    rope_theta = *rt;
                }
                LayerKind::MultiHeadAttention {
                    hidden_size: hs,
                    num_heads,
                    num_kv_heads,
                    rope_theta: rt,
                    ..
                } => {
                    mha_blocks += 1;
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if num_attention_heads == 0 {
                        num_attention_heads = *num_heads;
                    }
                    if num_key_value_heads == 0 {
                        num_key_value_heads = *num_kv_heads;
                    }
                    rope_theta = *rt;
                }
                LayerKind::MlaAttention {
                    hidden_size: hs,
                    num_heads,
                    ..
                } => {
                    mha_blocks += 1;
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if num_attention_heads == 0 {
                        num_attention_heads = *num_heads;
                    }
                }
                LayerKind::SwiGluMlp {
                    hidden_size: hs,
                    intermediate_size: is,
                    ..
                }
                | LayerKind::GeluMlp {
                    hidden_size: hs,
                    intermediate_size: is,
                    ..
                }
                | LayerKind::MoeBlock {
                    hidden_size: hs,
                    intermediate_size: is,
                    ..
                } => {
                    if hidden_size == 0 {
                        hidden_size = *hs;
                    }
                    if intermediate_size == 0 {
                        intermediate_size = *is;
                    }
                }
                LayerKind::RmsNorm { dim, eps } => {
                    if hidden_size == 0 {
                        hidden_size = *dim;
                    }
                    rms_norm_eps = *eps;
                }
                LayerKind::Linear {
                    in_features,
                    out_features,
                    ..
                } => {
                    if hidden_size == 0 {
                        hidden_size = *in_features;
                    }
                    if (layer.name == "lm_head" || layer.name.ends_with(".lm_head"))
                        && vocab_size == 0
                    {
                        vocab_size = *out_features;
                    }
                }
                _ => {}
            }
        }

        let num_hidden_layers = meta_usize("num_hidden_layers").unwrap_or_else(|| {
            if transformer_blocks > 0 {
                transformer_blocks
            } else if mha_blocks > 0 {
                mha_blocks
            } else {
                model.layers.len().max(1)
            }
        });
        if num_attention_heads == 0 {
            num_attention_heads = 1;
        }
        if num_key_value_heads == 0 {
            num_key_value_heads = num_attention_heads;
        }
        if hidden_size == 0 {
            hidden_size = 64;
        }
        if intermediate_size == 0 {
            intermediate_size = hidden_size * 4;
        }
        if vocab_size == 0 {
            vocab_size = 32000;
        }
        let tie_word_embeddings = model
            .metadata
            .get("tie_word_embeddings")
            .is_some_and(|v| v == "true");
        let model_type = if model.architecture_family.trim().is_empty() {
            "synop_custom".to_owned()
        } else {
            sanitize_ident(&model.architecture_family.to_ascii_lowercase(), false)
        };

        Self {
            model_type,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            rms_norm_eps,
            rope_theta,
            tie_word_embeddings,
        }
    }

    fn to_config_json(&self, model: &SynopCanonicalModel, model_class: &str) -> String {
        let mut s = String::with_capacity(512);
        let _ = writeln!(s, "{{");
        let _ = writeln!(s, "  \"architectures\": [{}],", json_str(model_class));
        let _ = writeln!(s, "  \"model_type\": {},", json_str(&self.model_type));
        let _ = writeln!(s, "  \"synop_canonical_name\": {},", json_str(&model.name));
        let _ = writeln!(
            s,
            "  \"synop_source_dialect\": {},",
            json_str(model.source_dialect.as_str())
        );
        let _ = writeln!(s, "  \"vocab_size\": {},", self.vocab_size);
        let _ = writeln!(s, "  \"hidden_size\": {},", self.hidden_size);
        let _ = writeln!(s, "  \"intermediate_size\": {},", self.intermediate_size);
        let _ = writeln!(s, "  \"num_hidden_layers\": {},", self.num_hidden_layers);
        let _ = writeln!(
            s,
            "  \"num_attention_heads\": {},",
            self.num_attention_heads
        );
        let _ = writeln!(
            s,
            "  \"num_key_value_heads\": {},",
            self.num_key_value_heads
        );
        let _ = writeln!(s, "  \"rms_norm_eps\": {},", json_f64(self.rms_norm_eps));
        let _ = writeln!(s, "  \"rope_theta\": {},", json_f64(self.rope_theta));
        let _ = write!(s, "  \"tie_word_embeddings\": {}", self.tie_word_embeddings);

        let reserved = [
            "architectures",
            "model_type",
            "synop_canonical_name",
            "synop_source_dialect",
            "vocab_size",
            "hidden_size",
            "intermediate_size",
            "num_hidden_layers",
            "num_attention_heads",
            "num_key_value_heads",
            "rms_norm_eps",
            "rope_theta",
            "tie_word_embeddings",
        ];
        for (k, v) in &model.metadata {
            if reserved.contains(&k.as_str()) {
                continue;
            }
            let _ = write!(s, ",\n  {}: {}", json_str(k), json_str(v));
        }
        let _ = writeln!(s, "\n}}");
        s
    }
}

pub(super) fn emit_huggingface(model: &SynopCanonicalModel) -> TranslateResult<EmittedArtifact> {
    let plan = EmitPlan::build(model, false);
    let summary = HfSummary::extract(model);
    let config_class = format!("{}Config", plan.class_name);
    let model_class = format!("{}Model", plan.class_name);
    let mut warnings = Vec::new();
    let mut s = String::with_capacity(8192);

    let _ = writeln!(
        s,
        "\"\"\"Generated by SynOP CodeEmitter (target: huggingface)."
    );
    let _ = writeln!(
        s,
        "Canonical model: {} (source: {}, family: {}).\"\"\"\n",
        model.name,
        model.source_dialect.as_str(),
        model.architecture_family
    );
    let _ = writeln!(s, "from __future__ import annotations\n");
    let _ = writeln!(s, "import math");
    let _ = writeln!(s, "import torch");
    let _ = writeln!(s, "import torch.nn as nn");
    let _ = writeln!(s, "import torch.nn.functional as F");
    let _ = writeln!(
        s,
        "from transformers import PretrainedConfig, PreTrainedModel\n"
    );

    emit_pytorch_helpers(&mut s, &plan.helpers);

    // PretrainedConfig subclass
    let _ = writeln!(s, "class {config_class}(PretrainedConfig):");
    let _ = writeln!(s, "    model_type = {}\n", py_str(&summary.model_type));
    let _ = writeln!(s, "    def __init__(");
    let _ = writeln!(s, "        self,");
    let _ = writeln!(s, "        vocab_size: int = {},", summary.vocab_size);
    let _ = writeln!(s, "        hidden_size: int = {},", summary.hidden_size);
    let _ = writeln!(
        s,
        "        intermediate_size: int = {},",
        summary.intermediate_size
    );
    let _ = writeln!(
        s,
        "        num_hidden_layers: int = {},",
        summary.num_hidden_layers
    );
    let _ = writeln!(
        s,
        "        num_attention_heads: int = {},",
        summary.num_attention_heads
    );
    let _ = writeln!(
        s,
        "        num_key_value_heads: int = {},",
        summary.num_key_value_heads
    );
    let _ = writeln!(
        s,
        "        rms_norm_eps: float = {},",
        fmt_f64(summary.rms_norm_eps)
    );
    let _ = writeln!(
        s,
        "        rope_theta: float = {},",
        fmt_f64(summary.rope_theta)
    );
    let _ = writeln!(
        s,
        "        tie_word_embeddings: bool = {},",
        py_bool(summary.tie_word_embeddings)
    );
    let _ = writeln!(s, "        **kwargs,");
    let _ = writeln!(s, "    ) -> None:");
    let _ = writeln!(
        s,
        "        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)"
    );
    let _ = writeln!(s, "        self.vocab_size = vocab_size");
    let _ = writeln!(s, "        self.hidden_size = hidden_size");
    let _ = writeln!(s, "        self.intermediate_size = intermediate_size");
    let _ = writeln!(s, "        self.num_hidden_layers = num_hidden_layers");
    let _ = writeln!(s, "        self.num_attention_heads = num_attention_heads");
    let _ = writeln!(s, "        self.num_key_value_heads = num_key_value_heads");
    let _ = writeln!(s, "        self.rms_norm_eps = rms_norm_eps");
    let _ = writeln!(s, "        self.rope_theta = rope_theta\n\n");

    // PreTrainedModel subclass
    let _ = writeln!(s, "class {model_class}(PreTrainedModel):");
    let _ = writeln!(s, "    config_class = {config_class}\n");
    let _ = writeln!(
        s,
        "    def __init__(self, config: {config_class} | None = None) -> None:"
    );
    let _ = writeln!(
        s,
        "        config = config if config is not None else {config_class}()"
    );
    let _ = writeln!(s, "        super().__init__(config)");
    for layer in &model.layers {
        let field = plan
            .layer_idents
            .get(&layer.name)
            .cloned()
            .unwrap_or_else(|| sanitize_ident(&layer.name, false));
        let init_expr = pytorch_layer_init(&layer.name, &layer.kind, &mut warnings);
        let _ = writeln!(s, "        self.{field} = {init_expr}");
    }
    if let Some((emb, head)) = find_tied_embedding_and_head(model) {
        if let (Some(ef), Some(hf)) = (plan.layer_idents.get(&emb), plan.layer_idents.get(&head)) {
            let _ = writeln!(s, "        if config.tie_word_embeddings:");
            let _ = writeln!(s, "            self.{hf}.weight = self.{ef}.weight");
        }
    }
    let _ = writeln!(s, "        self.post_init()\n");

    let sig_args = py_signature_args(&plan);
    let _ = writeln!(s, "    def forward(self, {sig_args}):");
    emit_pytorch_forward_body(&mut s, model, &plan, &mut warnings);

    let mut extra_files = BTreeMap::new();
    extra_files.insert(
        "config.json".to_owned(),
        summary.to_config_json(model, &model_class),
    );

    Ok(EmittedArtifact {
        model_name: model.name.clone(),
        source_dialect: model.source_dialect,
        target_dialect: FrameworkDialect::HuggingFace,
        code: s,
        extra_files,
        warnings,
    })
}
