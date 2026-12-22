//! Phase 3 Universal HuggingFace Architecture Loader (`HfConfig`, `WeightKeyMapper`,
//! dyn-compatible `ModelArchitectureRecipe` SPI, and `ArchitectureRegistry` with 9 built-in
//! architecture family recipes covering 35+ HF `model_type`s across Language, Multilingual,
//! Multimodal/VLM, Diffusion/Flow, World Models, Physical AI / VLA Robotics, and SSM/Hybrid).

mod frontier_models;
mod frontier_stack;
mod language_multimodal;
mod registry;
mod sequence_embodied;
mod special_domains;

pub use frontier_models::{
    DiffusionGemmaRecipe, KimiK3Recipe, LLaDARecipe, NemotronLatentMoeRecipe,
    RaonHelmertMhcRecipe, TiDARRecipe,
};
pub use frontier_stack::{
    DeepSeekV4Recipe, FrontierCompositeLayer, FrontierCompositeStack, MiniMaxM4Msa2Recipe,
    Qwen4FrontierRecipe,
};
pub use language_multimodal::{
    CausalGqaDecoderRecipe, DeepSeekMlaRecipe, DiffusionFlowDiTRecipe, MultilingualEncDecRecipe,
    MultilingualEncoderRecipe, MultimodalVlmRecipe,
};
pub use registry::{
    ArchitectureRegistry, BuiltArchitecture, HfConfig, ModelArchitectureRecipe, WeightKeyMapper,
    WeightKeyRule,
};
pub use sequence_embodied::{
    HNetRecipe, HybridSsmRecipe, LinearAttentionHybridRecipe, LoopedTransformerRecipe,
    PhysicalVlaRecipe, WorldModelRecipe,
};
pub use special_domains::{
    AelifNeuromorphicRecipe, ConformerAudioRecipe, ConvNeXtVisionRecipe, Fno2dPdeRecipe,
    GaussianSplatting3dRecipe, GraphTransformerGpsRecipe, InstantNgpNerfRecipe,
    RnntConformerAsrRecipe, SpikformerRecipe, TttTitansRecipe,
};
