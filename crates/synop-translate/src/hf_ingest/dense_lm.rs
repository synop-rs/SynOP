use crate::ir::{
    CanonicalDType, GraphOp, LayerKind, SynopCanonicalModel, TranslateResult,
};

use super::common::{
    append_moe_block, append_pre_norm_rmsnorm_block, compute_head_dim, make_node,
    record_common_lm_meta, require_positive, require_positive_f64, validate_gqa, ConfigReader,
    HfFamily,
};

// ============================================================================
// 1 & 3: Llama & Mistral
// ============================================================================

pub(super) fn build_llama_or_mistral(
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

pub(super) fn build_qwen(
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

pub(super) fn build_gemma(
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
// 8: GPT-2 / GPT-NeoX (LayerNorm + GeluMlp)
// ============================================================================

pub(super) fn build_gpt(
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
