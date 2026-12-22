use crate::ir::{
    CanonicalDType, GraphOp, LayerKind, SynopCanonicalModel, TranslateResult,
};

use super::common::{
    compute_head_dim, make_node, require_positive, require_positive_f64, ConfigReader,
    HfFamily,
};

// ============================================================================
// 9: ViT / DINOv2 / SigLIP (Conv2d patch embed + LayerNorm + MHA + GeluMlp)
// ============================================================================

pub(super) fn build_vit_family(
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

pub(super) fn build_whisper(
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

pub(super) fn build_dit_or_flux(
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
