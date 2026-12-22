use crate::ir::{
    CanonicalDType, GraphOp, LayerKind, SynopCanonicalModel, TranslateResult,
};

use super::common::{
    append_moe_block, compute_head_dim, make_node, record_common_lm_meta, require_positive,
    require_positive_f64, validate_gqa, ConfigReader,
};

// ============================================================================
// 5: DeepSeek-V2 / DeepSeek-V3 (MLA + MoE)
// ============================================================================

pub(super) fn build_deepseek(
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

pub(super) fn build_mixtral(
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

pub(super) fn build_mamba(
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
