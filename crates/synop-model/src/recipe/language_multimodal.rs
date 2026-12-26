use std::sync::Arc;

use synop_compute::ComputeContext;
use synop_nn::{
    AttentionMaskMode, ConditionedDiTBlock, ConditionedDiTConfig, Linear, PortModule,
    PositionEncodingKind, SplitMix64, TensorPacket, UniversalAttention, UniversalAttentionConfig,
};

use crate::topology::{
    ModelArchFamily, ModelGraphBuilder, ModelResult, ModelRoleCapabilities, NetRole,
};

use super::registry::{BuiltArchitecture, HfConfig, ModelArchitectureRecipe, WeightKeyMapper};

// ============================================================================
// 9 Built-in Universal HuggingFace Architecture Recipes
// ============================================================================

/// 1. Causal GQA Decoder Recipe (`llama`, `mistral`, `qwen2`, `qwen3`, `gemma`, `gemma2`, `gemma3`,
///    `yi`, `phi3`, `internlm2`, `cohere`).
pub struct CausalGqaDecoderRecipe;

impl ModelArchitectureRecipe for CausalGqaDecoderRecipe {
    fn family_name(&self) -> &'static str {
        "causal_gqa_decoder"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "llama", "mistral", "qwen2", "qwen3", "gemma", "gemma2", "gemma3", "yi", "phi3",
            "internlm2", "cohere",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rope_theta,
        );
        // Auto-detect model-family nuances from HF config.json
        if matches!(cfg.model_type.as_str(), "qwen3" | "gemma3")
            || cfg.raw.get_bool("qk_norm").unwrap_or(false)
        {
            attn_cfg.qk_norm = true;
            attn_cfg.qk_norm_eps = cfg.rms_norm_eps;
        }
        if let Some(cap) = cfg.raw.get_f32("attn_logit_softcapping") {
            attn_cfg.logit_softcap = Some(cap);
        }
        if let Some(sw) = cfg.raw.get_usize("sliding_window") {
            if sw > 0 {
                attn_cfg.mask_mode = AttentionMaskMode::SlidingWindow { window_size: sw };
            }
        }

        let backbone: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::DecoderOnlyLlm,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, backbone)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.layers.0.self_attn.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 2. DeepSeek-V2 / V3 / R1 Multi-Head Latent Attention (MLA) Recipe.
pub struct DeepSeekMlaRecipe;

impl ModelArchitectureRecipe for DeepSeekMlaRecipe {
    fn family_name(&self) -> &'static str {
        "deepseek_mla"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["deepseek_v2", "deepseek_v3", "deepseek_r1"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let q_lora_rank = cfg.raw.get_usize("q_lora_rank").unwrap_or(cfg.hidden_size / 2).max(2);
        let kv_lora_rank = cfg.raw.get_usize("kv_lora_rank").unwrap_or(cfg.hidden_size / 2).max(2);
        let head_dim = (cfg.hidden_size / cfg.num_attention_heads).max(2);
        let qk_head_dim = cfg
            .raw
            .get_usize("qk_nope_head_dim")
            .map(|n| n + cfg.raw.get_usize("qk_rope_head_dim").unwrap_or(0))
            .unwrap_or(head_dim);
        let v_head_dim = cfg.raw.get_usize("v_head_dim").unwrap_or(head_dim);

        let backbone: Arc<dyn PortModule> = Arc::new(UniversalAttention::new_mla(
            ctx,
            cfg.hidden_size,
            cfg.num_attention_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_head_dim,
            v_head_dim,
            AttentionMaskMode::Causal,
            PositionEncodingKind::Rope {
                theta: cfg.rope_theta,
                pos_offset: 0,
            },
            &mut rng,
        )?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::MixtureOfExperts,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, backbone)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.layers.0.self_attn.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 3. Multilingual Bidirectional Encoder Recipe (`bert`, `xlm-roberta`, `roberta`, `deberta-v2`,
///    `camembert`, `albert`, `bge`, `e5`).
pub struct MultilingualEncoderRecipe;

impl ModelArchitectureRecipe for MultilingualEncoderRecipe {
    fn family_name(&self) -> &'static str {
        "multilingual_encoder"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "bert",
            "xlm-roberta",
            "roberta",
            "deberta-v2",
            "camembert",
            "albert",
            "bge",
            "e5",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let enc_cfg =
            UniversalAttentionConfig::bidirectional(cfg.hidden_size, cfg.num_attention_heads, false);
        let encoder: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &enc_cfg, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::EmbeddingReranker,
            ModelRoleCapabilities::ENCODER_ONLY
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::TEXT_ENCODER, encoder)?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_exact("encoder.layer.0.attention.self.query.weight", "text_encoder::q_proj.weight");
        km.add_exact("encoder.layer.0.attention.self.key.weight", "text_encoder::k_proj.weight");
        km.add_exact("encoder.layer.0.attention.self.value.weight", "text_encoder::v_proj.weight");
        km.add_exact("encoder.layer.0.attention.output.dense.weight", "text_encoder::o_proj.weight");
        km.add_prefix("encoder.layer.0.attention.", "text_encoder::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 4. Multilingual Encoder-Decoder Recipe (`t5`, `mt5`, `mbart`, `bart`, `whisper`, `nllb`, `m2m_100`).
pub struct MultilingualEncDecRecipe;

impl ModelArchitectureRecipe for MultilingualEncDecRecipe {
    fn family_name(&self) -> &'static str {
        "multilingual_encoder_decoder"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["t5", "mt5", "mbart", "bart", "whisper", "nllb", "m2m_100"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let enc_cfg =
            UniversalAttentionConfig::bidirectional(cfg.hidden_size, cfg.num_attention_heads, false);
        let dec_cfg = UniversalAttentionConfig::cross_attention(
            cfg.hidden_size,
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
        );
        let encoder: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &enc_cfg, &mut rng)?);
        let decoder: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &dec_cfg, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let arch_fam = if cfg.model_type == "whisper" {
            ModelArchFamily::AudioSpeech
        } else {
            ModelArchFamily::EncoderDecoder
        };
        let mut caps = ModelRoleCapabilities::ENCODER_DECODER
            .union(ModelRoleCapabilities::CAUSAL_LM)
            .union(ModelRoleCapabilities::MULTILINGUAL)
            .union(ModelRoleCapabilities::MULTI_LORA);
        if cfg.model_type == "whisper" {
            caps = caps.union(ModelRoleCapabilities::AUDIO_INPUT);
        }

        let instance = ModelGraphBuilder::new(cfg.to_synop_model_config(arch_fam, caps), ctx.device().handle())?
            .add_port_subnet(NetRole::TEXT_ENCODER, encoder)?
            .add_port_subnet(NetRole::CROSS_ATTN_DECODER, decoder)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::TEXT_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::CROSS_ATTN_DECODER,
                TensorPacket::PORT_ENCODER_KV,
            )?
            .connect_ports(
                NetRole::CROSS_ATTN_DECODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_exact("encoder.block.0.layer.0.SelfAttention.q.weight", "text_encoder::q_proj.weight");
        km.add_exact("encoder.block.0.layer.0.SelfAttention.k.weight", "text_encoder::k_proj.weight");
        km.add_exact("encoder.block.0.layer.0.SelfAttention.v.weight", "text_encoder::v_proj.weight");
        km.add_exact("encoder.block.0.layer.0.SelfAttention.o.weight", "text_encoder::o_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.q.weight", "cross_attn_decoder::q_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.k.weight", "cross_attn_decoder::k_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.v.weight", "cross_attn_decoder::v_proj.weight");
        km.add_exact("decoder.block.0.layer.1.EncDecAttention.o.weight", "cross_attn_decoder::o_proj.weight");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 5. Multimodal Vision-Language (VLM) Recipe (`qwen2_vl`, `qwen2_5_vl`, `qwen3_vl`, `llava`,
///    `internvl`, `paligemma`, `idefics3`) with 3D M-RoPE backbone!
pub struct MultimodalVlmRecipe;

impl ModelArchitectureRecipe for MultimodalVlmRecipe {
    fn family_name(&self) -> &'static str {
        "multimodal_vlm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "qwen2_vl",
            "qwen2_5_vl",
            "qwen3_vl",
            "llava",
            "internvl",
            "paligemma",
            "idefics3",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let vis_dim = cfg
            .raw
            .get("vision_config")
            .and_then(|v| v.get_usize("hidden_size"))
            .unwrap_or(cfg.hidden_size);
        let vis_heads = cfg
            .raw
            .get("vision_config")
            .and_then(|v| v.get_usize("num_heads").or_else(|| v.get_usize("num_attention_heads")))
            .unwrap_or(cfg.num_attention_heads)
            .max(1);

        let vis_cfg = UniversalAttentionConfig::bidirectional(vis_dim, vis_heads, false);
        let vis_enc: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &vis_cfg, &mut rng)?);
        let projector = Arc::new(Linear::new_with_bias(ctx, vis_dim, cfg.hidden_size, &mut rng)?);

        // Configure 3D M-RoPE if head_dim is divisible by 2 and >= 6 (else standard 1D RoPE)
        let mut lm_cfg = UniversalAttentionConfig::causal_gqa(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rope_theta,
        );
        let hd = lm_cfg.head_dim;
        if hd >= 6 && hd % 2 == 0 {
            let a0 = ((hd / 3) / 2).max(1) * 2;
            let a1 = ((hd / 3) / 2).max(1) * 2;
            let a2 = hd - a0 - a1;
            if a2 >= 2 && a2 % 2 == 0 {
                lm_cfg.pos_encoding = PositionEncodingKind::MultiAxisRope {
                    theta: cfg.rope_theta,
                    axis_dims: [a0, a1, a2],
                };
            }
        }
        let backbone: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &lm_cfg, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::MultimodalVlm,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::VISION_ENCODER, vis_enc)?
            .add_unary_subnet(NetRole::PROJECTOR, projector)?
            .add_port_subnet(NetRole::BACKBONE, backbone)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::PROJECTOR,
                TensorPacket::PORT_INPUT,
            )?
            .connect_ports(
                NetRole::PROJECTOR,
                TensorPacket::PORT_OUTPUT,
                NetRole::BACKBONE,
                TensorPacket::PORT_HIDDEN,
            )?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("visual.blocks.0.attn.", "vision_encoder::");
        km.add_prefix("visual.merger.mlp.0.", "projector::");
        km.add_prefix("multi_modal_projector.linear_1.", "projector::");
        km.add_prefix("model.layers.0.self_attn.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 6. Diffusion / Rectified Flow DiT Recipe (`dit`, `flux`, `sd3`, `sd3_5`, `wan`, `cogvideox`,
///    `pixart`, `hunyuan_video`).
pub struct DiffusionFlowDiTRecipe;

impl ModelArchitectureRecipe for DiffusionFlowDiTRecipe {
    fn family_name(&self) -> &'static str {
        "diffusion_flow_dit"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "dit",
            "flux",
            "sd3",
            "sd3_5",
            "wan",
            "cogvideox",
            "pixart",
            "hunyuan_video",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_cond = cfg.raw.get_usize("pooled_projection_dim").unwrap_or(cfg.hidden_size);
        let text_dim = cfg.raw.get_usize("joint_attention_dim").unwrap_or(cfg.hidden_size);

        let text_enc_cfg =
            UniversalAttentionConfig::bidirectional(text_dim, cfg.num_attention_heads, false);
        let text_enc: Arc<dyn PortModule> =
            Arc::new(UniversalAttention::new_gqa(ctx, &text_enc_cfg, &mut rng)?);

        let mut dit_cfg = ConditionedDiTConfig::standard(
            cfg.hidden_size,
            d_cond,
            cfg.num_attention_heads,
            cfg.intermediate_size,
        );
        dit_cfg.cross_attn_kv_dim = Some(text_dim);
        dit_cfg.norm_eps = cfg.rms_norm_eps;
        let dit_block: Arc<dyn PortModule> =
            Arc::new(ConditionedDiTBlock::new(ctx, &dit_cfg, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::DiffusionFlow,
            ModelRoleCapabilities::DIFFUSION_FLOW
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::TEXT_ENCODER, text_enc)?
            .add_port_subnet(NetRole::FLOW_VELOCITY_NET, dit_block)?
            .connect_ports(
                NetRole::TEXT_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::FLOW_VELOCITY_NET,
                TensorPacket::PORT_ENCODER_KV,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("text_encoder.layers.0.self_attn.", "text_encoder::");
        km.add_prefix("transformer_blocks.0.", "flow_velocity_net::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}
