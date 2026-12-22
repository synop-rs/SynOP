use super::types::{
    CanonicalDType, LayerKind, ParamRole, ParamSpec, SynopCanonicalModel, TensorLayout,
};

impl SynopCanonicalModel {
    /// Synthesizes canonical SynOP parameter inventory (`OutIn`, `Oihw`, unfused Q/K/V) from `layers`.
    pub fn synthesize_canonical_params(&mut self) {
        self.params.clear();
        let mut first_embed: Option<String> = None;
        let tie_emb = self
            .metadata
            .get("tie_word_embeddings")
            .is_some_and(|v| v == "true");

        for layer in &self.layers {
            let p = &layer.name;
            match &layer.kind {
                LayerKind::Linear {
                    in_features,
                    out_features,
                    bias,
                } => {
                    let is_lm_head = p == "lm_head" || p.ends_with(".lm_head");
                    let tied = if tie_emb && is_lm_head {
                        first_embed.clone()
                    } else {
                        None
                    };
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![*out_features as i64, *in_features as i64],
                        dtype: CanonicalDType::F32,
                        role: if tied.is_some() {
                            ParamRole::TiedAlias
                        } else {
                            ParamRole::Weight
                        },
                        layout: TensorLayout::OutIn,
                        tied_to: tied,
                    });
                    if *bias {
                        self.params.push(ParamSpec {
                            name: format!("{p}.bias"),
                            shape: vec![*out_features as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Bias,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                    }
                }
                LayerKind::Embedding {
                    vocab_size,
                    embed_dim,
                } => {
                    let wname = format!("{p}.weight");
                    if first_embed.is_none() {
                        first_embed = Some(wname.clone());
                    }
                    self.params.push(ParamSpec {
                        name: wname,
                        shape: vec![*vocab_size as i64, *embed_dim as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                }
                LayerKind::RmsNorm { dim, .. } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![*dim as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                }
                LayerKind::LayerNorm {
                    dim,
                    elementwise_affine,
                    ..
                } => {
                    if *elementwise_affine {
                        self.params.push(ParamSpec {
                            name: format!("{p}.weight"),
                            shape: vec![*dim as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                        self.params.push(ParamSpec {
                            name: format!("{p}.bias"),
                            shape: vec![*dim as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Bias,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                    }
                }
                LayerKind::GroupNorm { num_channels, .. } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![*num_channels as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.bias"),
                        shape: vec![*num_channels as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Bias,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                }
                LayerKind::Conv2d {
                    in_channels,
                    out_channels,
                    kernel_h,
                    kernel_w,
                    bias,
                    ..
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.weight"),
                        shape: vec![
                            *out_channels as i64,
                            *in_channels as i64,
                            *kernel_h as i64,
                            *kernel_w as i64,
                        ],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::Oihw,
                        tied_to: None,
                    });
                    if *bias {
                        self.params.push(ParamSpec {
                            name: format!("{p}.bias"),
                            shape: vec![*out_channels as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Bias,
                            layout: TensorLayout::RowMajor,
                            tied_to: None,
                        });
                    }
                }
                LayerKind::MultiHeadAttention {
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    bias,
                    ..
                } => {
                    let q_dim = num_heads * head_dim;
                    let kv_dim = num_kv_heads * head_dim;
                    for (proj, out_d, in_d) in [
                        ("q_proj", q_dim, *hidden_size),
                        ("k_proj", kv_dim, *hidden_size),
                        ("v_proj", kv_dim, *hidden_size),
                        ("o_proj", *hidden_size, q_dim),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                        if *bias {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.bias"),
                                shape: vec![out_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Bias,
                                layout: TensorLayout::RowMajor,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::MlaAttention {
                    hidden_size,
                    num_heads,
                    kv_lora_rank,
                    q_lora_rank,
                    rope_head_dim,
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.q_a_proj.weight"),
                        shape: vec![*q_lora_rank as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.kv_a_proj.weight"),
                        shape: vec![(*kv_lora_rank + *rope_head_dim) as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.o_proj.weight"),
                        shape: vec![*hidden_size as i64, (*num_heads * *rope_head_dim) as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                }
                LayerKind::SwiGluMlp {
                    hidden_size,
                    intermediate_size,
                    bias,
                } => {
                    for (proj, out_d, in_d) in [
                        ("gate_proj", *intermediate_size, *hidden_size),
                        ("up_proj", *intermediate_size, *hidden_size),
                        ("down_proj", *hidden_size, *intermediate_size),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                        if *bias {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.bias"),
                                shape: vec![out_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Bias,
                                layout: TensorLayout::RowMajor,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::GeluMlp {
                    hidden_size,
                    intermediate_size,
                    bias,
                } => {
                    for (proj, out_d, in_d) in [
                        ("fc1", *intermediate_size, *hidden_size),
                        ("fc2", *hidden_size, *intermediate_size),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                        if *bias {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.bias"),
                                shape: vec![out_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Bias,
                                layout: TensorLayout::RowMajor,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::MoeBlock {
                    hidden_size,
                    intermediate_size,
                    num_experts,
                    ..
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.gate.weight"),
                        shape: vec![*num_experts as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    for e in 0..*num_experts {
                        for (proj, out_d, in_d) in [
                            ("w1", *intermediate_size, *hidden_size),
                            ("w2", *hidden_size, *intermediate_size),
                            ("w3", *intermediate_size, *hidden_size),
                        ] {
                            self.params.push(ParamSpec {
                                name: format!("{p}.experts.{e}.{proj}.weight"),
                                shape: vec![out_d as i64, in_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Weight,
                                layout: TensorLayout::OutIn,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::SsmMamba {
                    hidden_size,
                    state_size,
                    conv_kernel,
                } => {
                    self.params.push(ParamSpec {
                        name: format!("{p}.in_proj.weight"),
                        shape: vec![(*hidden_size * 2) as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.conv1d.weight"),
                        shape: vec![*hidden_size as i64, 1, *conv_kernel as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.A_log"),
                        shape: vec![*hidden_size as i64, *state_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    self.params.push(ParamSpec {
                        name: format!("{p}.out_proj.weight"),
                        shape: vec![*hidden_size as i64, *hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::OutIn,
                        tied_to: None,
                    });
                }
                LayerKind::TransformerBlock {
                    hidden_size,
                    num_heads,
                    num_kv_heads,
                    intermediate_size,
                    swiglu,
                    ..
                } => {
                    let head_dim = if *num_heads > 0 {
                        hidden_size / num_heads
                    } else {
                        *hidden_size
                    };
                    let q_dim = num_heads * head_dim;
                    let kv_dim = num_kv_heads * head_dim;
                    self.params.push(ParamSpec {
                        name: format!("{p}.input_layernorm.weight"),
                        shape: vec![*hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    for (proj, out_d, in_d) in [
                        ("self_attn.q_proj", q_dim, *hidden_size),
                        ("self_attn.k_proj", kv_dim, *hidden_size),
                        ("self_attn.v_proj", kv_dim, *hidden_size),
                        ("self_attn.o_proj", *hidden_size, q_dim),
                    ] {
                        self.params.push(ParamSpec {
                            name: format!("{p}.{proj}.weight"),
                            shape: vec![out_d as i64, in_d as i64],
                            dtype: CanonicalDType::F32,
                            role: ParamRole::Weight,
                            layout: TensorLayout::OutIn,
                            tied_to: None,
                        });
                    }
                    self.params.push(ParamSpec {
                        name: format!("{p}.post_attention_layernorm.weight"),
                        shape: vec![*hidden_size as i64],
                        dtype: CanonicalDType::F32,
                        role: ParamRole::Weight,
                        layout: TensorLayout::RowMajor,
                        tied_to: None,
                    });
                    if *swiglu {
                        for (proj, out_d, in_d) in [
                            ("mlp.gate_proj", *intermediate_size, *hidden_size),
                            ("mlp.up_proj", *intermediate_size, *hidden_size),
                            ("mlp.down_proj", *hidden_size, *intermediate_size),
                        ] {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.weight"),
                                shape: vec![out_d as i64, in_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Weight,
                                layout: TensorLayout::OutIn,
                                tied_to: None,
                            });
                        }
                    } else {
                        for (proj, out_d, in_d) in [
                            ("mlp.fc1", *intermediate_size, *hidden_size),
                            ("mlp.fc2", *hidden_size, *intermediate_size),
                        ] {
                            self.params.push(ParamSpec {
                                name: format!("{p}.{proj}.weight"),
                                shape: vec![out_d as i64, in_d as i64],
                                dtype: CanonicalDType::F32,
                                role: ParamRole::Weight,
                                layout: TensorLayout::OutIn,
                                tied_to: None,
                            });
                        }
                    }
                }
                LayerKind::Dropout { .. } | LayerKind::Custom { .. } => {}
            }
        }
    }
}
