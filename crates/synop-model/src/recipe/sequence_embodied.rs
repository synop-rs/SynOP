use std::sync::Arc;

use synop_compute::ComputeContext;
use synop_nn::{
    ActionConditionedDynamics, ActionConditionedDynamicsConfig, ActionHeadMode,
    ActionSafetyConfig, ContinuousActionHead, HNetBlock, HNetConfig, HybridSequenceBlock,
    InputInjectionMode, Linear, LinearAttention, LinearAttentionConfig, LinearAttentionVariant,
    LoopedTransformerBlock, LoopedTransformerConfig, PortModule, SequenceMixer, SplitMix64,
    SsmBlock, TensorPacket, UniversalAttention, UniversalAttentionConfig,
};

use crate::topology::{
    ModelArchFamily, ModelGraphBuilder, ModelResult, ModelRoleCapabilities, NetRole,
};

use super::registry::{BuiltArchitecture, HfConfig, ModelArchitectureRecipe, WeightKeyMapper};

/// 7. Action-Conditioned World Model Recipe (`cosmos_world`, `genie`, `vjepa2_ac`, `diamond`,
/// `dreamer_v3`, `oasis`).
pub struct WorldModelRecipe;

impl ModelArchitectureRecipe for WorldModelRecipe {
    fn family_name(&self) -> &'static str {
        "world_model_dynamics"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "cosmos_world",
            "genie",
            "vjepa2_ac",
            "diamond",
            "dreamer_v3",
            "oasis",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_action = cfg.raw.get_usize("action_dim").unwrap_or(6);
        let with_reward = cfg.raw.get_bool("with_reward_head").unwrap_or(true);

        let vis_enc = Arc::new(Linear::new_with_bias(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            &mut rng,
        )?);
        let dyn_cfg = ActionConditionedDynamicsConfig {
            d_latent: cfg.hidden_size,
            d_action,
            d_cond: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            d_ff: cfg.intermediate_size,
            with_reward_head: with_reward,
            norm_eps: cfg.rms_norm_eps,
        };
        let dynamics: Arc<dyn PortModule> =
            Arc::new(ActionConditionedDynamics::new(ctx, &dyn_cfg, &mut rng)?);
        let world_dec = Arc::new(Linear::new_with_bias(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            &mut rng,
        )?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::WorldModel,
            ModelRoleCapabilities::WORLD_ROLLOUT
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::DIFFUSION_FLOW)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_unary_subnet(NetRole::VISION_ENCODER, vis_enc)?
            .add_port_subnet(NetRole::DYNAMICS_MODEL, dynamics)?
            .add_unary_subnet(NetRole::WORLD_DECODER, world_dec)?
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_LATENT,
            )?
            .connect_ports(
                NetRole::DYNAMICS_MODEL,
                TensorPacket::PORT_LATENT,
                NetRole::WORLD_DECODER,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("world_encoder.", "vision_encoder::");
        km.add_prefix("dynamics.", "dynamics_model::");
        km.add_prefix("world_decoder.", "world_decoder::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 8. Physical AI / VLA Robotics Policy Recipe (`pi0`, `openvla`, `act`, `groot`, `octo`,
/// `smolvla`, `lerobot_diffusion`) with automatic `GATE-07` FP32 pinning & `ActionSafetyConfig`!
pub struct PhysicalVlaRecipe;

impl ModelArchitectureRecipe for PhysicalVlaRecipe {
    fn family_name(&self) -> &'static str {
        "physical_vla_policy"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "pi0",
            "openvla",
            "act",
            "groot",
            "octo",
            "smolvla",
            "lerobot_diffusion",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let proprio_dim = cfg.raw.get_usize("proprio_dim").unwrap_or(7);
        let action_dim = cfg.raw.get_usize("action_dim").unwrap_or(7);
        let horizon = cfg
            .raw
            .get_usize("chunk_size")
            .or_else(|| cfg.raw.get_usize("action_horizon"))
            .unwrap_or(8);
        let action_limit = cfg.raw.get_f32("action_bound").unwrap_or(1.0);
        let max_delta = cfg.raw.get_f32("max_delta_per_step");
        let mode = match cfg.model_type.as_str() {
            "pi0" | "groot" | "lerobot_diffusion" => ActionHeadMode::FlowVelocity,
            _ => ActionHeadMode::DirectRegression,
        };

        let vis_enc = Arc::new(Linear::new_with_bias(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            &mut rng,
        )?);
        let proprio_enc = Arc::new(Linear::new_with_bias(
            ctx,
            proprio_dim,
            cfg.hidden_size,
            &mut rng,
        )?);
        let safety = ActionSafetyConfig::symmetric(action_dim, action_limit, max_delta)?;
        let action_head: Arc<dyn PortModule> = Arc::new(ContinuousActionHead::new(
            ctx,
            cfg.hidden_size,
            cfg.hidden_size,
            horizon,
            action_dim,
            mode,
            safety,
            &mut rng,
        )?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::PhysicalVlaPolicy,
            ModelRoleCapabilities::PHYSICAL_CONTROL
                .union(ModelRoleCapabilities::ACTION_CHUNKING)
                .union(ModelRoleCapabilities::VISION_INPUT)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_unary_subnet(NetRole::VISION_ENCODER, vis_enc)?
            // PROPRIO_ENCODER & ACTION_HEAD automatically receive GATE-07 FP32 coord pinning in ModelGraphBuilder!
            .add_unary_subnet(NetRole::PROPRIO_ENCODER, proprio_enc)?
            .add_port_subnet(NetRole::ACTION_HEAD, action_head)?
            .connect_ports(
                NetRole::VISION_ENCODER,
                TensorPacket::PORT_OUTPUT,
                NetRole::ACTION_HEAD,
                TensorPacket::PORT_COND,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("vision_backbone.", "vision_encoder::");
        km.add_prefix("proprio_proj.", "proprio_encoder::");
        km.add_prefix("action_head.", "action_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 9. Hybrid State-Space Model (SSM) Recipe (`mamba`, `mamba2`, `jamba`, `zamba`, `rwkv6`).
pub struct HybridSsmRecipe;

impl ModelArchitectureRecipe for HybridSsmRecipe {
    fn family_name(&self) -> &'static str {
        "hybrid_ssm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["mamba", "mamba2", "jamba", "zamba", "rwkv6"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_state = cfg
            .raw
            .get_usize("state_size")
            .or_else(|| cfg.raw.get_usize("d_state"))
            .unwrap_or(16);
        let ssm = Arc::new(SsmBlock::new(ctx, cfg.hidden_size, d_state, &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::SSM_STATEFUL)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_unary_subnet(NetRole::BACKBONE, ssm)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("backbone.layers.0.mixer.", "backbone::");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 10. Unified Linear Attention & Hybrid Attention-SSM Equivalence Recipe
/// (`linear_attention`, `kda`, `kimi_linear`, `gdn`, `gdn2`, `qwen3_next`, `deltanet`, `gla`, `retnet`, `rwkv7`).
/// Instantiates [`HybridSequenceBlock`] holding a class-equivalent `Arc<dyn SequenceMixer>`
/// ([`LinearAttention`] backed by Layer 1 CPU + fused CUDA NVRTC `linear_attention_recurrence`!).
pub struct LinearAttentionHybridRecipe;

impl ModelArchitectureRecipe for LinearAttentionHybridRecipe {
    fn family_name(&self) -> &'static str {
        "linear_attention"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &[
            "linear_attention",
            "kda",
            "kimi_linear",
            "gdn",
            "gdn2",
            "qwen3_next",
            "deltanet",
            "gla",
            "retnet",
            "rwkv7",
            "mamba2_ssd",
        ]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let variant = match cfg.model_type.as_str() {
            "kda" | "kimi_linear" => LinearAttentionVariant::Kda,
            "gdn" | "qwen3_next" => LinearAttentionVariant::Gdn,
            "gdn2" | "rwkv7" => LinearAttentionVariant::Gdn2,
            "deltanet" => LinearAttentionVariant::DeltaNet,
            "gla" => LinearAttentionVariant::Gla,
            "retnet" => LinearAttentionVariant::RetNet,
            "mamba2_ssd" => LinearAttentionVariant::Mamba2Ssd,
            _ => match cfg.raw.get_str("linear_attn_variant").unwrap_or("gdn") {
                "kda" => LinearAttentionVariant::Kda,
                "gdn2" => LinearAttentionVariant::Gdn2,
                "deltanet" => LinearAttentionVariant::DeltaNet,
                "gla" => LinearAttentionVariant::Gla,
                "retnet" => LinearAttentionVariant::RetNet,
                "mamba2_ssd" => LinearAttentionVariant::Mamba2Ssd,
                "standard" => LinearAttentionVariant::StandardLinear,
                _ => LinearAttentionVariant::Gdn,
            },
        };
        let mut la_cfg =
            LinearAttentionConfig::for_variant(variant, cfg.hidden_size, cfg.num_attention_heads);
        la_cfg.norm_eps = cfg.rms_norm_eps;
        if let Some(dk) = cfg.raw.get_usize("head_k_dim") {
            la_cfg.head_k_dim = dk;
        }
        if let Some(dv) = cfg.raw.get_usize("head_v_dim") {
            la_cfg.head_v_dim = dv;
        }

        let mixer: Arc<dyn SequenceMixer> = Arc::new(LinearAttention::new(ctx, &la_cfg, &mut rng)?);
        let block: Arc<dyn PortModule> = Arc::new(HybridSequenceBlock::new(
            ctx,
            mixer,
            cfg.intermediate_size,
            cfg.rms_norm_eps,
            &mut rng,
        )?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::SSM_STATEFUL)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, block)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.layers.0.linear_attn.", "backbone::mixer.");
        km.add_prefix("model.layers.0.self_attn.", "backbone::mixer.");
        km.add_prefix("model.layers.0.mlp.", "backbone::mlp.");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 11. Looped Transformer Recipe (`inkling_mini`, `ouro`, `huginn`, `looped_transformer`)
/// with weight-tied recurrent depth, input anchoring, sinusoidal step embedding, and ACT early-exit!
pub struct LoopedTransformerRecipe;

impl ModelArchitectureRecipe for LoopedTransformerRecipe {
    fn family_name(&self) -> &'static str {
        "looped_transformer"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["inkling_mini", "ouro", "huginn", "looped_transformer"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let max_loops = cfg
            .raw
            .get_usize("num_loops")
            .or_else(|| cfg.raw.get_usize("max_loops"))
            .unwrap_or(6);
        let min_loops = cfg.raw.get_usize("min_loops").unwrap_or(1).min(max_loops);
        let halting_threshold = cfg.raw.get_f32("halting_threshold");
        let injection = match cfg.model_type.as_str() {
            "huginn" | "ouro" => InputInjectionMode::Gated,
            _ => InputInjectionMode::Additive,
        };

        let attn_cfg = UniversalAttentionConfig::causal_gqa(
            cfg.hidden_size,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.rope_theta,
        );
        let mixer: Arc<dyn SequenceMixer> =
            Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
        let loop_cfg = LoopedTransformerConfig {
            d_model: cfg.hidden_size,
            d_ff: cfg.intermediate_size,
            min_loops,
            max_loops,
            input_injection: injection,
            use_step_embedding: true,
            halting_threshold,
            norm_eps: cfg.rms_norm_eps,
        };
        let core: Arc<dyn PortModule> =
            Arc::new(LoopedTransformerBlock::new(ctx, loop_cfg, vec![mixer], &mut rng)?);
        let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::DecoderOnlyLlm,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::KV_CACHE)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, core)?
            .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("model.loop_body.", "backbone::recurrent_body.");
        km.add_prefix("model.prelude.", "backbone::prelude_proj.");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}

/// 12. H-Net Dynamic Chunking Byte-Level Hierarchical Recipe (`hnet`, `hnet_byte`, `dynamic_chunk_hnet`)
/// operating tokenizer-free on raw UTF-8 bytes with Track A1 `flash_attn_varlen` ragged main backbone!
pub struct HNetRecipe;

impl ModelArchitectureRecipe for HNetRecipe {
    fn family_name(&self) -> &'static str {
        "hnet_dynamic_chunking"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["hnet", "hnet_byte", "dynamic_chunk_hnet"]
    }

    fn build(
        &self,
        ctx: &ComputeContext,
        cfg: &HfConfig,
        seed: u64,
    ) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed);
        let d_byte = cfg.raw.get_usize("d_byte").unwrap_or(cfg.hidden_size);
        let d_main = cfg.raw.get_usize("d_main").unwrap_or(cfg.hidden_size);
        let boundary_threshold = cfg.raw.get_f32("boundary_threshold").unwrap_or(0.5);
        let hnet_cfg = HNetConfig {
            d_byte,
            d_main,
            n_main_heads: cfg.num_attention_heads,
            n_main_kv_heads: cfg.num_key_value_heads,
            d_ff_byte: d_byte * 2,
            d_ff_main: cfg.intermediate_size,
            boundary_threshold,
            norm_eps: cfg.rms_norm_eps,
        };
        let block: Arc<dyn PortModule> = Arc::new(HNetBlock::new(ctx, hnet_cfg, &mut rng)?);
        let byte_lm_head = Arc::new(Linear::new(ctx, d_byte, cfg.vocab_size.min(256).max(256), &mut rng)?);

        let synop_cfg = cfg.to_synop_model_config(
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM
                .union(ModelRoleCapabilities::SSM_STATEFUL)
                .union(ModelRoleCapabilities::MULTILINGUAL)
                .union(ModelRoleCapabilities::MULTI_LORA),
        );
        let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
            .add_port_subnet(NetRole::BACKBONE, block)?
            .add_unary_subnet(NetRole::LM_HEAD, byte_lm_head)?
            .connect_ports(
                NetRole::BACKBONE,
                TensorPacket::PORT_OUTPUT,
                NetRole::LM_HEAD,
                TensorPacket::PORT_INPUT,
            )?
            .build()?;

        let mut km = WeightKeyMapper::new();
        km.add_prefix("hnet.main_backbone.", "backbone::main_backbone.");
        km.add_prefix("hnet.router.", "backbone::router.");
        km.add_prefix("lm_head.", "lm_head::");
        Ok(BuiltArchitecture {
            instance,
            key_mapper: km,
            family_name: self.family_name(),
            model_type: cfg.model_type.clone(),
        })
    }
}
