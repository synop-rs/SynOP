use std::sync::Arc;

use synop_3d::{GaussianSplat3dScene, InstantNgpNerfModel};
use synop_audio::{ConformerBlock, RnntTransducerModel};
use synop_compute::{AelifParams, ComputeContext, HashGridConfig};
use synop_dtype::{PhiloxKey, RngDomain};
use synop_nn::{
    AelifSpikingBlock, Fno2dBlock, GraphTransformerGpsBlock, Linear, PortModule, SpikformerBlock,
    SpikformerConfig, SplitMix64, TensorPacket, TttLinearBlock,
};
use synop_vision::ConvNeXtBlock;

use crate::topology::{
    ModelArchFamily, ModelGraphBuilder, ModelResult, ModelRoleCapabilities, NetRole,
};

use super::registry::{BuiltArchitecture, HfConfig, ModelArchitectureRecipe, WeightKeyMapper};

// ============================================================================
// 22–26: Special-Domain Architecture Recipes (SNN, GNN/GPS, 2D FNO, Conformer, TTT/Titans)
// ============================================================================

#[inline]
fn philox_init_rng(seed: u64, recipe_salt: u64) -> SplitMix64 {
    SplitMix64::from_philox_key(PhiloxKey::from_seed_domain(
        seed ^ recipe_salt,
        RngDomain::WEIGHT_INIT,
    ))
}

fn build_single_port_backbone_instance(
    ctx: &ComputeContext,
    cfg: &HfConfig,
    backbone: Arc<dyn PortModule>,
    family: ModelArchFamily,
    caps: ModelRoleCapabilities,
    family_name: &'static str,
    seed: u64,
) -> ModelResult<BuiltArchitecture> {
    let mut rng = philox_init_rng(seed, 0x5EC1);
    let head = Arc::new(Linear::new(ctx, cfg.hidden_size, cfg.vocab_size, &mut rng)?);
    let synop_cfg = cfg.to_synop_model_config(family, caps);
    let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
        .add_port_subnet(NetRole::BACKBONE, backbone)?
        .add_unary_subnet(NetRole::LM_HEAD, head)?
        .connect_ports(
            NetRole::BACKBONE,
            TensorPacket::PORT_OUTPUT,
            NetRole::LM_HEAD,
            TensorPacket::PORT_INPUT,
        )?
        .build()?;
    let mut km = WeightKeyMapper::new();
    km.add_prefix("backbone.", "backbone::");
    km.add_prefix("head.", "lm_head::");
    Ok(BuiltArchitecture {
        instance,
        key_mapper: km,
        family_name,
        model_type: cfg.model_type.clone(),
    })
}

/// Builds a standalone domain-native `PortModule` DAG (no spurious `LM_HEAD`) for models whose
/// backbone emits terminal outputs directly (e.g. RNN-T `[T, V]`, 3DGS `[H, W, 3]`, NeRF `[N, 4]`).
fn build_standalone_port_recipe_instance(
    ctx: &ComputeContext,
    cfg: &HfConfig,
    backbone: Arc<dyn PortModule>,
    family: ModelArchFamily,
    caps: ModelRoleCapabilities,
    family_name: &'static str,
) -> ModelResult<BuiltArchitecture> {
    let synop_cfg = cfg.to_synop_model_config(family, caps);
    let instance = ModelGraphBuilder::new(synop_cfg, ctx.device().handle())?
        .add_port_subnet(NetRole::BACKBONE, backbone)?
        .build()?;
    let mut km = WeightKeyMapper::new();
    km.add_prefix("backbone.", "backbone::");
    Ok(BuiltArchitecture {
        instance,
        key_mapper: km,
        family_name,
        model_type: cfg.model_type.clone(),
    })
}

/// 22. Spikformer SNN Recipe (`spikformer`, `snn_transformer`, `snn`).
pub struct SpikformerRecipe;

impl ModelArchitectureRecipe for SpikformerRecipe {
    fn family_name(&self) -> &'static str {
        "spikformer_snn"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["spikformer", "snn_transformer", "snn"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x5A1C);
        let spk_cfg = SpikformerConfig {
            hidden_size: cfg.hidden_size,
            num_heads: cfg.num_attention_heads.max(1),
            ffn_hidden: cfg.intermediate_size,
            num_timesteps: cfg.raw.get_usize("snn_timesteps").unwrap_or(4).max(1),
            beta: cfg.raw.get_f32("snn_beta").unwrap_or(0.85),
            threshold: cfg.raw.get_f32("snn_threshold").unwrap_or(1.0),
        };
        let blk = Arc::new(SpikformerBlock::new(ctx, spk_cfg, &mut rng)?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::SpikingNeuralNet,
            ModelRoleCapabilities::SPIKING_STATE,
            self.family_name(),
            seed,
        )
    }
}

/// 23. Graph Transformer GPS Recipe (`graph_gps`, `graph_transformer`, `gatv2`).
pub struct GraphTransformerGpsRecipe;

impl ModelArchitectureRecipe for GraphTransformerGpsRecipe {
    fn family_name(&self) -> &'static str {
        "graph_transformer_gps"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["graph_gps", "graph_transformer", "gatv2"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x6A72);
        let blk = Arc::new(GraphTransformerGpsBlock::new(
            ctx,
            cfg.hidden_size,
            cfg.num_attention_heads.max(1),
            cfg.intermediate_size,
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::CustomDag,
            ModelRoleCapabilities::ENCODER_ONLY,
            self.family_name(),
            seed,
        )
    }
}

/// 24. 2D Fourier Neural Operator Recipe (`fno2d`, `fourier_neural_operator`).
pub struct Fno2dPdeRecipe;

impl ModelArchitectureRecipe for Fno2dPdeRecipe {
    fn family_name(&self) -> &'static str {
        "fno2d_pde"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["fno2d", "fourier_neural_operator"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xF402);
        let gh = cfg.raw.get_usize("grid_height").unwrap_or(4).max(2);
        let gw = cfg.raw.get_usize("grid_width").unwrap_or(4).max(2);
        let mh = cfg.raw.get_usize("modes_h").unwrap_or(2).min(gh).max(1);
        let mw = cfg.raw.get_usize("modes_w").unwrap_or(2).min(gw).max(1);
        let blk = Arc::new(Fno2dBlock::new(ctx, cfg.hidden_size, gh, gw, mh, mw, &mut rng)?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::NeuralOperatorPde,
            ModelRoleCapabilities::ENCODER_ONLY,
            self.family_name(),
            seed,
        )
    }
}

/// 25. Conformer Audio Recipe (`conformer`, `whisper_conformer`, `audio_conformer`).
pub struct ConformerAudioRecipe;

impl ModelArchitectureRecipe for ConformerAudioRecipe {
    fn family_name(&self) -> &'static str {
        "conformer_audio"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["conformer", "whisper_conformer", "audio_conformer"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xC0AF);
        let k = cfg.raw.get_usize("conv_kernel_size").unwrap_or(5);
        let odd_k = if k % 2 == 0 { k + 1 } else { k.max(3) };
        let blk = Arc::new(ConformerBlock::new(
            ctx,
            cfg.hidden_size,
            cfg.num_attention_heads.max(1),
            cfg.intermediate_size,
            odd_k,
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::AudioSpeech,
            ModelRoleCapabilities::AUDIO_INPUT.union(ModelRoleCapabilities::ENCODER_ONLY),
            self.family_name(),
            seed,
        )
    }
}

/// 26. Test-Time Training / Titans Recipe (`ttt`, `ttt_linear`, `titans`).
pub struct TttTitansRecipe;

impl ModelArchitectureRecipe for TttTitansRecipe {
    fn family_name(&self) -> &'static str {
        "ttt_linear_titans"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["ttt", "ttt_linear", "titans"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x7771);
        let mb = cfg.raw.get_usize("ttt_mini_batch_size").unwrap_or(4).max(1);
        let base_lr = cfg.raw.get_f32("ttt_base_lr").unwrap_or(0.1);
        let blk = Arc::new(TttLinearBlock::new(ctx, cfg.hidden_size, mb, base_lr, &mut rng)?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::HybridSsmAttention,
            ModelRoleCapabilities::CAUSAL_LM.union(ModelRoleCapabilities::SSM_STATEFUL),
            self.family_name(),
            seed,
        )
    }
}

/// 27. `timm`/`torchvision` Modern Vision Recipe (`convnext`, `convnextv2`, `swin`, `mobilenet_v3`, `efficientnet`).
pub struct ConvNeXtVisionRecipe;

impl ModelArchitectureRecipe for ConvNeXtVisionRecipe {
    fn family_name(&self) -> &'static str {
        "convnext_vision_timm"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["convnext", "convnextv2", "swin", "mobilenet_v3", "efficientnet"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xC0A7);
        let gh = cfg.raw.get_usize("grid_height").unwrap_or(4).max(2);
        let gw = cfg.raw.get_usize("grid_width").unwrap_or(4).max(2);
        let k = cfg.raw.get_usize("kernel_size").unwrap_or(7).max(3);
        let blk = Arc::new(ConvNeXtBlock::new(
            ctx,
            cfg.hidden_size,
            gh,
            gw,
            k,
            4,
            1e-6,
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::VisionTransformer,
            ModelRoleCapabilities::VISION_INPUT.union(ModelRoleCapabilities::ENCODER_ONLY),
            self.family_name(),
            seed,
        )
    }
}

/// 28. RNN-Transducer ASR Recipe (`rnnt_conformer`, `conformer_rnnt`, `transducer_asr`).
pub struct RnntConformerAsrRecipe;

impl ModelArchitectureRecipe for RnntConformerAsrRecipe {
    fn family_name(&self) -> &'static str {
        "rnnt_conformer_asr"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["rnnt_conformer", "conformer_rnnt", "transducer_asr"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xA5A7);
        let joint_dim = cfg.raw.get_usize("joint_dim").unwrap_or(cfg.hidden_size).max(8);
        let vocab = cfg.vocab_size.max(8);
        let blank_id = cfg.raw.get_usize("blank_id").unwrap_or(0).min(vocab - 1);
        let blk = Arc::new(RnntTransducerModel::new(
            ctx,
            cfg.hidden_size,
            joint_dim,
            vocab,
            blank_id,
            &mut rng,
        )?);
        build_standalone_port_recipe_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::AudioSpeech,
            ModelRoleCapabilities::AUDIO_INPUT,
            self.family_name(),
        )
    }
}

/// 29. 3D Gaussian Splatting Recipe (`gaussian_splatting`, `3dgs`, `gsplat`).
pub struct GaussianSplatting3dRecipe;

impl ModelArchitectureRecipe for GaussianSplatting3dRecipe {
    fn family_name(&self) -> &'static str {
        "gaussian_splatting_3d"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["gaussian_splatting", "3dgs", "gsplat"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0x3D65);
        let n_gauss = cfg.raw.get_usize("num_gaussians").unwrap_or(32).max(1);
        let blk = Arc::new(GaussianSplat3dScene::new(ctx, n_gauss, &mut rng)?);
        build_standalone_port_recipe_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::GeometricEquivariant3d,
            ModelRoleCapabilities::GEOMETRIC_3D,
            self.family_name(),
        )
    }
}

/// 30. Instant-NGP Multi-Resolution HashGrid NeRF Recipe (`instant_ngp`, `nerf_hashgrid`, `nerf`).
pub struct InstantNgpNerfRecipe;

impl ModelArchitectureRecipe for InstantNgpNerfRecipe {
    fn family_name(&self) -> &'static str {
        "instant_ngp_nerf"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["instant_ngp", "nerf_hashgrid", "nerf"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xAE4F);
        let hg_cfg = HashGridConfig {
            num_levels: cfg.raw.get_usize("num_levels").unwrap_or(4).max(1),
            table_size: cfg.raw.get_usize("table_size").unwrap_or(512).max(16),
            feat_dim: cfg.raw.get_usize("feat_dim").unwrap_or(2).max(1),
            base_resolution: cfg.raw.get_usize("base_resolution").unwrap_or(4).max(2) as u32,
            per_level_scale: cfg.raw.get_f32("per_level_scale").unwrap_or(1.5),
        };
        let blk = Arc::new(InstantNgpNerfModel::new(ctx, hg_cfg, cfg.hidden_size.max(16), &mut rng)?);
        build_standalone_port_recipe_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::GeometricEquivariant3d,
            ModelRoleCapabilities::GEOMETRIC_3D,
            self.family_name(),
        )
    }
}

/// 31. AELIF (Adaptive Exponential LIF / AdEx) Neuromorphic Recipe (`aelif_snn`, `adex_snn`).
pub struct AelifNeuromorphicRecipe;

impl ModelArchitectureRecipe for AelifNeuromorphicRecipe {
    fn family_name(&self) -> &'static str {
        "aelif_neuromorphic_snn"
    }
    fn supported_model_types(&self) -> &[&'static str] {
        &["aelif_snn", "adex_snn"]
    }
    fn build(&self, ctx: &ComputeContext, cfg: &HfConfig, seed: u64) -> ModelResult<BuiltArchitecture> {
        let mut rng = philox_init_rng(seed, 0xAE1F);
        let t_steps = cfg.raw.get_usize("time_steps").unwrap_or(6).max(1);
        let blk = Arc::new(AelifSpikingBlock::new(
            ctx,
            cfg.hidden_size,
            t_steps,
            AelifParams::adapting(),
            &mut rng,
        )?);
        build_single_port_backbone_instance(
            ctx,
            cfg,
            blk,
            ModelArchFamily::SpikingNeuralNet,
            ModelRoleCapabilities::SPIKING_STATE,
            self.family_name(),
            seed,
        )
    }
}
