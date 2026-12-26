use std::sync::Arc;

use synop_compute::ComputeContext;
use synop_nn::{
    AffinityKind, EngramConfig, EngramMemoryBlock, GatedResidualConnection, Linear,
    LinearAttention, LinearAttentionConfig, LinearAttentionVariant, LutTokenCanonicalizer,
    ManifoldHyperConnection, MemoryTableResidency, MoeBalancePolicy, MoeDispatchPolicy, Module,
    NoopParamOverlay, ParamOverlay, PortModule, ResidualConnection, ResidualStreamState,
    RoutingSelection, SequenceMixer, SparseAttentionBlock, SparseAttentionConfig,
    SparseAttentionVariant, SplitMix64, StandardResidual, TensorPacket, UniversalMoeBlock,
    UniversalMoeConfig, PORT_LOOKAHEAD_HIDDEN,
};

use crate::topology::{
    ModelArchFamily, ModelGraphBuilder, ModelResult, ModelRoleCapabilities, NetRole,
};

use super::registry::{BuiltArchitecture, HfConfig, ModelArchitectureRecipe, WeightKeyMapper};

// ============================================================================
// 2026 Frontier Composite Stack & Recipes (13–18)
// ============================================================================

/// Composable 2026 Frontier Transformer Stack unifying:
/// - Pillar 1: Pluggable [`ResidualConnection`] (`Standard`, `Sinkhorn mHC`, `Raon Helmert mHC`,
///   `GatedResidual`, `Full/Block AttentionResidual`)
/// - Pillar 2: Pluggable [`SequenceMixer`] (`MSA2`, `DSA`, `CSA`, `HCA`, `QSA`, `GatedMla`, `GDN`, `KDA`, `GQA`)
///   with optional 2-Layer Lookahead wiring (`x'_{n-2} -> PORT_LOOKAHEAD_HIDDEN`)
/// - Pillar 3: 6-SPI [`UniversalMoeBlock`] (Latent Bottleneck, Group-Limited TopK, Aux-Loss-Free Bias, Shared Experts)
/// - Pillar 4: Optional [`EngramMemoryBlock`] conditional $O(1)$ N-gram memory
pub struct FrontierCompositeLayer {
    pub mixer: Arc<dyn SequenceMixer>,
    pub moe: UniversalMoeBlock,
    pub conn_attn: Arc<dyn ResidualConnection>,
    pub conn_ffn: Arc<dyn ResidualConnection>,
    pub engram: Option<EngramMemoryBlock>,
}

pub struct FrontierCompositeStack {
    pub layers: Vec<FrontierCompositeLayer>,
    pub num_branches: usize,
    pub use_block_history: bool,
    pub use_two_layer_lookahead: bool,
}

impl Module for FrontierCompositeStack {
    fn param_refs(&self) -> Vec<&synop_compute::DenseTensor> {
        let mut out = Vec::new();
        for l in &self.layers {
            out.extend(l.mixer.param_refs());
            out.extend(l.conn_attn.connection_param_refs());
            out.extend(l.moe.param_refs());
            out.extend(l.conn_ffn.connection_param_refs());
            if let Some(ref eng) = l.engram {
                out.extend(eng.param_refs());
            }
        }
        out
    }

    fn param_muts(&mut self) -> Vec<&mut synop_compute::DenseTensor> {
        let mut out = Vec::new();
        for l in &mut self.layers {
            out.extend(l.moe.param_muts());
            if let Some(ref mut eng) = l.engram {
                out.extend(eng.param_muts());
            }
        }
        out
    }

    fn named_parameters(&self, prefix: &str) -> Vec<(String, &synop_compute::DenseTensor)> {
        let p = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let mut out = Vec::new();
        for (i, l) in self.layers.iter().enumerate() {
            out.extend(l.mixer.named_parameters(&format!("{p}layers.{i}.mixer")));
            out.extend(
                l.conn_attn
                    .connection_named_parameters(&format!("{p}layers.{i}.conn_attn")),
            );
            out.extend(l.moe.named_parameters(&format!("{p}layers.{i}.moe")));
            out.extend(
                l.conn_ffn
                    .connection_named_parameters(&format!("{p}layers.{i}.conn_ffn")),
            );
            if let Some(ref eng) = l.engram {
                out.extend(eng.named_parameters(&format!("{p}layers.{i}.engram")));
            }
        }
        out
    }
}

impl PortModule for FrontierCompositeStack {
    fn input_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_INPUT]
    }

    fn output_ports(&self) -> &[&'static str] {
        &[TensorPacket::PORT_OUTPUT]
    }

    fn forward_ports(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
    ) -> synop_compute::ComputeResult<TensorPacket> {
        self.forward_ports_with_overlay(ctx, inputs, "", &NoopParamOverlay)
    }

    fn forward_ports_with_overlay(
        &self,
        ctx: &ComputeContext,
        inputs: &TensorPacket,
        prefix: &str,
        overlay: &dyn ParamOverlay,
    ) -> synop_compute::ComputeResult<TensorPacket> {
        let x0 = inputs
            .get(TensorPacket::PORT_INPUT)
            .or_else(|| inputs.get(TensorPacket::PORT_HIDDEN))
            .ok_or(synop_compute::ComputeError::InvalidArgument(
                "FrontierCompositeStack requires 'input' or 'hidden' port",
            ))?;
        let mut state = if self.use_block_history {
            ResidualStreamState::init_depth_history(ctx, x0, 2)?
        } else if self.num_branches > 1 {
            ResidualStreamState::init_multi_branch(ctx, x0, self.num_branches)?
        } else {
            ResidualStreamState::single(x0.clone())
        };

        // Keep per-layer collapsed hidden history for MSA2 2-Layer Lookahead (`x'_{n-2}`).
        let mut lookahead_ring: Vec<synop_compute::DenseTensor> =
            Vec::with_capacity(self.layers.len() + 1);
        lookahead_ring.push(x0.clone());

        let lp = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };

        for (idx, layer) in self.layers.iter().enumerate() {
            let attn_in = layer.conn_attn.prepare_sublayer_input(ctx, &state)?;
            let mut pkt = TensorPacket::single(TensorPacket::PORT_INPUT, attn_in);
            if self.use_two_layer_lookahead && idx >= 2 {
                pkt.insert(PORT_LOOKAHEAD_HIDDEN, lookahead_ring[idx - 2].clone());
            }
            let (out_pkt, _) = layer.mixer.forward_sequence_with_state(
                ctx,
                &pkt,
                None,
                &format!("{lp}layers.{idx}.mixer"),
                overlay,
            )?;
            let attn_out = out_pkt
                .get(TensorPacket::PORT_OUTPUT)
                .ok_or(synop_compute::ComputeError::InvalidArgument(
                    "mixer missing output port",
                ))?;
            state = layer.conn_attn.merge_sublayer_output_with_overlay(
                ctx,
                &state,
                attn_out,
                &format!("{lp}layers.{idx}.conn_attn"),
                overlay,
            )?;

            // Actually inject Engram conditional memory delta into the active residual stream!
            if let Some(ref engram) = layer.engram {
                let cur_h = layer.conn_attn.prepare_sublayer_input(ctx, &state)?;
                let n_tok = cur_h.dims()[0] * cur_h.dims()[1];
                let token_ids: Vec<u32> = if let Some(tid_t) = inputs.get(EngramMemoryBlock::PORT_TOKEN_IDS) {
                    tid_t
                        .to_raw_bytes(ctx)?
                        .chunks_exact(4)
                        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]) as u32)
                        .collect()
                } else {
                    (0..n_tok).map(|t| (t as u32 % 128) + 1).collect()
                };
                let (eng_updated, _) = engram.forward_engram_with_overlay(
                    ctx,
                    &cur_h,
                    &token_ids,
                    &format!("{lp}layers.{idx}.engram"),
                    overlay,
                )?;
                let eng_delta = synop_compute::sub(ctx, &eng_updated, &cur_h)?;
                state = layer.conn_attn.merge_sublayer_output_with_overlay(
                    ctx,
                    &state,
                    &eng_delta,
                    &format!("{lp}layers.{idx}.conn_attn"),
                    overlay,
                )?;
            }

            let ffn_in = layer.conn_ffn.prepare_sublayer_input(ctx, &state)?;
            let (ffn_out, _) = layer.moe.forward_moe_with_overlay(
                ctx,
                &ffn_in,
                &format!("{lp}layers.{idx}.moe"),
                overlay,
            )?;
            state = layer.conn_ffn.merge_sublayer_output_with_overlay(
                ctx,
                &state,
                &ffn_out,
                &format!("{lp}layers.{idx}.conn_ffn"),
                overlay,
            )?;

            lookahead_ring.push(layer.conn_ffn.collapse_to_single(ctx, &state)?);
        }

        let final_out = if let Some(last) = self.layers.last() {
            last.conn_ffn.collapse_to_single(ctx, &state)?
        } else {
            x0.clone()
        };
        Ok(TensorPacket::single(TensorPacket::PORT_OUTPUT, final_out))
    }
}

pub(super) fn default_frontier_moe_cfg(cfg: &HfConfig, d_latent: Option<usize>) -> UniversalMoeConfig {
    let d = cfg.hidden_size;
    let num_experts = cfg.raw.get_usize("num_routed_experts").unwrap_or(4).max(2);
    let top_k = cfg
        .raw
        .get_usize("num_experts_per_tok")
        .unwrap_or(2)
        .min(num_experts)
        .max(1);
    let d_ffn = cfg
        .raw
        .get_usize("moe_intermediate_size")
        .unwrap_or((d * 2).max(16));
    UniversalMoeConfig {
        d_model: d,
        latent_dim: d_latent,
        use_latent_norm: d_latent.is_some(),
        num_routed_experts: num_experts,
        top_k,
        d_ffn_routed: d_ffn,
        num_shared_experts: 1,
        d_ffn_shared: d_ffn,
        gated_shared_expert: false,
        affinity: AffinityKind::Sigmoid,
        selection: RoutingSelection::GroupLimitedTopK {
            num_groups: 2.min(num_experts),
            topk_groups: 1,
        },
        norm_topk_prob: true,
        routed_scaling_factor: 1.0,
        balance_policy: MoeBalancePolicy::default(),
        dispatch_policy: MoeDispatchPolicy::Dropless,
        bias_update_gamma: 1e-3,
    }
}

pub(super) fn build_frontier_instance(
    ctx: &ComputeContext,
    cfg: &HfConfig,
    stack: FrontierCompositeStack,
    family_name: &'static str,
    seed: u64,
) -> ModelResult<BuiltArchitecture> {
    let mut rng = SplitMix64::new(seed ^ 0xF00D);
    let lm_head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);
    let synop_cfg = cfg.to_synop_model_config(
        ModelArchFamily::HybridSsmAttention,
        ModelRoleCapabilities::CAUSAL_LM
            .union(ModelRoleCapabilities::KV_CACHE)
            .union(ModelRoleCapabilities::MULTILINGUAL)
            .union(ModelRoleCapabilities::MULTI_LORA),
    );
    let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
        .add_port_subnet(NetRole::BACKBONE, Arc::new(stack))?
        .add_unary_subnet(NetRole::LM_HEAD, lm_head)?
        .connect_ports(
            NetRole::BACKBONE,
            TensorPacket::PORT_OUTPUT,
            NetRole::LM_HEAD,
            TensorPacket::PORT_INPUT,
        )?
        .build()?;
    let mut km = WeightKeyMapper::new();
    km.add_prefix("model.layers.", "backbone::layers.");
    km.add_prefix("lm_head.", "lm_head::");
    Ok(BuiltArchitecture {
        instance,
        key_mapper: km,
        family_name,
        model_type: cfg.model_type.clone(),
    })
}

/// 13. DeepSeek-V4 Frontier Recipe (`deepseek_v4`, `deepseek_v4_pro`):
///     Sinkhorn `mHC` + `CSA`/`HCA` Sparse Attention + Aux-Loss-Free Group-Limited `UniversalMoeBlock` + `Engram`.
pub struct DeepSeekV4Recipe;

impl ModelArchitectureRecipe for DeepSeekV4Recipe {
    fn family_name(&self) -> &'static str {
        "deepseek_v4_frontier"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["deepseek_v4", "deepseek_v4_pro"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let variant = if cfg.model_type.contains("pro") {
            SparseAttentionVariant::Hca
        } else {
            SparseAttentionVariant::Csa
        };
        let n_layers = cfg.num_hidden_layers.clamp(1, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let s_cfg = SparseAttentionConfig {
                variant,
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
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 1))?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 1) * 0x13),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_sinkhorn(4, 10, seed ^ ((i as u64 + 1) * 0x31))?,
            );
            let conn_ffn: Arc<dyn ResidualConnection> = Arc::new(
                ManifoldHyperConnection::new_sinkhorn(4, 10, seed ^ ((i as u64 + 1) * 0x37))?,
            );
            let engram = if i == 0 {
                let e_cfg = EngramConfig {
                    d_model: d,
                    d_mem: (d / 2).max(8),
                    ngram_orders: vec![2, 3],
                    heads_per_order: 2,
                    base_buckets_per_head: 67,
                    residency: MemoryTableResidency::DeviceHbm,
                };
                let canon = Arc::new(LutTokenCanonicalizer::identity(cfg.vocab_size.max(256)));
                Some(EngramMemoryBlock::new(ctx, e_cfg, canon, seed ^ 0xE1)?)
            } else {
                None
            };
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram,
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

/// 14. MiniMax M4 (`MSA2`) Recipe (`minimax_m4`, `minimax_msa2`, `msa2`):
///     2-Layer Lookahead `MSA2` (Shared-KV MQA + Rotary-Free Value + 4× SoftmaxPool + Shared-LSE KL)
///     + `UniversalMoeBlock` + Shared Expert.
pub struct MiniMaxM4Msa2Recipe;

impl ModelArchitectureRecipe for MiniMaxM4Msa2Recipe {
    fn family_name(&self) -> &'static str {
        "minimax_m4_msa2"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["minimax_m4", "minimax_msa2", "msa2"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(3, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let s_cfg = SparseAttentionConfig::msa2(
                d,
                cfg.num_attention_heads,
                head_dim,
                rotary_dim,
                (cfg.num_attention_heads / 2).max(1),
                rotary_dim.max(4),
                4,
                2,
            );
            let mixer: Arc<dyn SequenceMixer> =
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 10))?);
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 10) * 0x17),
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
                use_two_layer_lookahead: true,
            },
            self.family_name(),
            seed,
        )
    }
}

/// 15. Qwen4 / Qwen3.8-Next Frontier Recipe (`qwen4`, `qwen3_8_next`, `qwen_qsa`):
///     4-branch `GatedResidualConnection` + 3:1 `GDN` / `QSA` hybrid + `UniversalMoeBlock` + `Engram`.
pub struct Qwen4FrontierRecipe;

impl ModelArchitectureRecipe for Qwen4FrontierRecipe {
    fn family_name(&self) -> &'static str {
        "qwen4_frontier"
    }

    fn supported_model_types(&self) -> &[&'static str] {
        &["qwen4", "qwen3_8_next", "qwen_qsa"]
    }

    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = SplitMix64::new(seed ^ 0x404);
        let d = cfg.hidden_size;
        let head_dim = (d / cfg.num_attention_heads).max(8);
        let rotary_dim = (head_dim / 4).max(2) & !1;
        let n_layers = cfg.num_hidden_layers.clamp(2, 4);
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            let mixer: Arc<dyn SequenceMixer> = if i % 4 == 3 || i == n_layers - 1 {
                let s_cfg = SparseAttentionConfig {
                    variant: SparseAttentionVariant::Qsa,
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
                Arc::new(SparseAttentionBlock::new(ctx, s_cfg, None, seed ^ (i as u64 + 20))?)
            } else {
                let la_cfg = LinearAttentionConfig::for_variant(
                    LinearAttentionVariant::Gdn,
                    d,
                    cfg.num_attention_heads,
                );
                Arc::new(LinearAttention::new(ctx, &la_cfg, &mut rng)?)
            };
            let moe = UniversalMoeBlock::new(
                ctx,
                default_frontier_moe_cfg(cfg, None),
                seed ^ ((i as u64 + 20) * 0x19),
            )?;
            let conn_attn: Arc<dyn ResidualConnection> =
                Arc::new(GatedResidualConnection::new(ctx, d, 4, seed ^ (i as u64 + 91))?);
            let conn_ffn: Arc<dyn ResidualConnection> =
                Arc::new(GatedResidualConnection::new(ctx, d, 4, seed ^ (i as u64 + 97))?);
            let engram = if i == 0 {
                let e_cfg = EngramConfig {
                    d_model: d,
                    d_mem: (d / 2).max(8),
                    ngram_orders: vec![2],
                    heads_per_order: 2,
                    base_buckets_per_head: 67,
                    residency: MemoryTableResidency::HostOffload,
                };
                let canon = Arc::new(LutTokenCanonicalizer::identity(cfg.vocab_size.max(256)));
                Some(EngramMemoryBlock::new(ctx, e_cfg, canon, seed ^ 0xE2)?)
            } else {
                None
            };
            layers.push(FrontierCompositeLayer {
                mixer,
                moe,
                conn_attn,
                conn_ffn,
                engram,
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
