use std::sync::Arc;

use synop_compute::ComputeContext;
use synop_nn::{
    AttentionMaskMode, AttentionResidualConnection, LinearAttention, LinearAttentionConfig,
    LinearAttentionVariant, ManifoldHyperConnection, ResidualConnection, SequenceMixer,
    SparseAttentionBlock, SparseAttentionConfig, SparseAttentionVariant, SplitMix64,
    StandardResidual, UniversalAttention, UniversalAttentionConfig, UniversalMoeBlock,
};

use crate::topology::ModelResult;

use super::frontier_stack::{
    build_frontier_instance, default_frontier_moe_cfg, FrontierCompositeLayer,
    FrontierCompositeStack,
};
use super::registry::{BuiltArchitecture, HfConfig, ModelArchitectureRecipe};

/// 16. Moonshot Kimi K3 Recipe (`kimi_k3`, `kimi_attnres`):
///     Block `AttentionResidualConnection` + `KDA` / `GatedMla` hybrid + `UniversalMoeBlock`.
pub struct KimiK3Recipe;

impl ModelArchitectureRecipe for KimiK3Recipe {
    fn family_name(&self) -> &'static str {
        "kimi_k3_attnres"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["kimi_k3", "kimi_attnres"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0xC3C3);
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(2, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mixer: Arc<dyn SequenceMixer> = if i % 2 == 0 {
                let la_cfg = LinearAttentionConfig::for_variant(
                    LinearAttentionVariant::Kda,
                    d,
                    cfg.num_attention_heads,
                );
                Arc::new(LinearAttention::new(ctx, &la_cfg, &mut rng)?)
            } else {
                let s_cfg = SparseAttentionConfig::gated_mla(
                    d,
                    cfg.num_attention_heads,
                    head_dim,
                    rotary_dim,
                    4,
                    2,
                );
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 30))?)
            };
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 30) * 0x1D),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> = Arc::new(
                AttentionResidualConnection::block_attn_res(d, seed ^ (i as u64 + 51)),
            );
            let conn_ffn: Arc<dyn ResidualConnection> = Arc::new(
                AttentionResidualConnection::block_attn_res(d, seed ^ (i as u64 + 59)),
            );
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: true,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 17. KRAFTON Raon Recipe (`raon`, `raon_mhc`, `krafton_raon`):
///     Zero-iteration closed-form **Helmert-Radial `mHC`** (`RaonHelmertRadialProjector`)
///     + `DSA` Sparse Attention + `UniversalMoeBlock`.
pub struct RaonHelmertMhcRecipe;

impl ModelArchitectureRecipe for RaonHelmertMhcRecipe {
    fn family_name(&self) -> &'static str {
        "krafton_raon_mhc"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["raon", "raon_mhc", "krafton_raon"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(1, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let s_cfg = SparseAttentionConfig {
                variant: SparseAttentionVariant::Dsa,
                d_model: d,
                num_q_heads: cfg.num_attention_heads,
                head_dim,
                rotary_dim,
                num_indexer_heads: (cfg.num_attention_heads / 2).max(1),
                indexer_dim: rotary_dim.max(4),
                block_tokens: 4,
                top_k_blocks: 2,
                rope_theta: cfg.rope_theta,
                emit_kl_loss: false,
                use_output_gate: false,
            };
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 40))?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 40) * 0x23),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_raon_helmert(4, 0.0, seed ^ ((i as u64 + 40) * 0x41))?,
            );
            let conn_ffn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_raon_helmert(4, 0.0, seed ^ ((i as u64 + 40) * 0x47))?,
            );
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 4,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 18. NVIDIA Nemotron Latent MoE Recipe (`nemotron_latent_moe`, `latent_moe`):
///     `LatentBottleneckProjector` ($D \to d_{\text{lat}} = D/4 \to D$) `UniversalMoeBlock` + `GQA`.
pub struct NemotronLatentMoeRecipe;

impl ModelArchitectureRecipe for NemotronLatentMoeRecipe {
    fn family_name(&self) -> &'static str {
        "nemotron_latent_moe"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["nemotron_latent_moe", "latent_moe"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x7777);
        let d = cfg.hidden_size;
        let d_latent = cfg.raw.get_usize("moe_latent_size").unwrap_or((d / 4).max(4));
        let n_layers = cfg.num_hidden_layers.clamp(1, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, Some(d_latent)),
                seed ^ ((i as u64 + 50) * 0x29),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 19. LLaDA / Dream Bidirectional Masked Discrete Diffusion LLM Recipe (`llada`, `llada_moe`, `dream`):
///     Full-Bidirectional GQA (`AttentionMaskMode::Bidirectional`) + RoPE + `UniversalMoeBlock` / FFN.
pub struct LLaDARecipe;

impl ModelArchitectureRecipe for LLaDARecipe {
    fn family_name(&self) -> &'static str {
        "llada_discrete_diffusion"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["llada", "llada_moe", "dream"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x11AD);
        let d = cfg.hidden_size;
        let n_layers = cfg.num_hidden_layers.clamp(1, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            attn_cfg.mask_mode = AttentionMaskMode::Bidirectional;
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 60) * 0x2F),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 20. TiDAR ("Think in Diffusion, Talk in Autoregression") Hybrid Recipe (`tidar`, `tidar_hybrid`):
///     Uses `AttentionMaskMode::HybridPrefixBidirectional { prefix_len, block_len }` so ONE forward
///     pass simultaneously performs causal AR verification on the clean prefix AND bidirectional
///     block diffusion drafting on the suffix!
pub struct TiDARRecipe;

impl ModelArchitectureRecipe for TiDARRecipe {
    fn family_name(&self) -> &'static str {
        "tidar_hybrid_dlm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["tidar", "tidar_hybrid"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x71DA);
        let d = cfg.hidden_size;
        let prefix_len = cfg.raw.get_usize("tidar_prefix_len").unwrap_or(4);
        let block_len = cfg.raw.get_usize("tidar_block_len").unwrap_or(4).max(1);
        let n_layers = cfg.num_hidden_layers.clamp(1, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            attn_cfg.mask_mode = AttentionMaskMode::HybridPrefixBidirectional {
                prefix_len,
                block_len,
            };
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 70) * 0x35),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 21. DiffusionGemma / BD3-LM Block-Diffusion Recipe (`diffusion_gemma`, `gemma_dlm`):
///     Combines Gemma QK-RMSNorm + Logit Softcap (`30.0`) with `AttentionMaskMode::BlockDiffusion { block_size }`
///     for exact prefix KV-cache reuse across semi-AR diffusion blocks!
pub struct DiffusionGemmaRecipe;

impl ModelArchitectureRecipe for DiffusionGemmaRecipe {
    fn family_name(&self) -> &'static str {
        "diffusion_gemma_block_dlm"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["diffusion_gemma", "gemma_dlm"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x6E3A);
        let d = cfg.hidden_size;
        let block_size = cfg.raw.get_usize("diffusion_block_size").unwrap_or(4).max(1);
        let softcap = cfg.raw.get_f32("attn_logit_softcapping").unwrap_or(30.0);
        let n_layers = cfg.num_hidden_layers.clamp(1, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mut attn_cfg = UniversalAttentionConfig::causal_gqa(
                d,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                cfg.rope_theta,
            );
            attn_cfg.mask_mode = AttentionMaskMode::BlockDiffusion { block_size };
            attn_cfg.qk_norm = true;
            attn_cfg.logit_softcap = Some(softcap);
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(UniversalAttention::new_gqa(ctx, &attn_cfg, &mut rng)?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 80) * 0x3B),
            )?;
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn: Arc::new(StandardResidual),
                conn_ffn: Arc::new(StandardResidual),
                engram: None,
            });
        }
        build_frontier_instance(
            ctx,
            cfg,
            FrontierCompositeStack {
                layers,
                num_branches: 1,
                use_block_history: false,
                use_two_layer_lookahead: false,
            },
            self.family_name(),
            seed,
        )
    }
}
