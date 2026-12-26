//! Pillar 3 — 6-SPI Universal Composable MoE Engine (`synop-nn::moe`):
//! Decomposes Mixture-of-Experts into 6 orthogonal, hot-swappable SPIs covering DeepSeek-V3/V4,
//! Qwen3-MoE, Mixtral, NVIDIA Nemotron Latent MoE, and MiniMax-M4 (Aux-Stream Shared Expert):
//! 1. [`MoeTokenProjector`] SPI: [`IdentityProjector`] vs [`LatentBottleneckProjector`]
//!    (`W_down: D -> d_latent`, `W_up: d_latent -> D`; splits cleanly before/after EP `All-to-All`!).
//! 2. [`MoeRouter`] SPI: [`AffinityKind`] (`Softmax`/`Sigmoid`), [`RoutingSelection`]
//!    (`StandardTopK` / DeepSeek `GroupLimitedTopK`), and DeepSeek-V3 [`AuxLossFreeBiasState`]
//!    (selection uses `affinity + bias`, gate weights use bias-free `affinity`, step updates via
//!    `bias_e += gamma * sign(avg_load - load_e)` with zero main-loss interference!).
//! 3. [`MoeBalancePolicy`] & [`MoeRoutingTelemetry`]: combines Aux-Loss-Free Bias, Complementary
//!    Sequence-Wise Aux Loss, Switch Global Aux Loss, and Router Z-Loss.
//! 4. [`MoeDispatchPolicy`][]: Dropless (GPU [`moe_topk_permute_fwd`] + [`moe_unpermute_combine_fwd`])
//!    vs Capacity-Factor Token Dropping (`FirstCome` / `HighestProb`).
//! 5. [`MoeExpertBank`] SPI (`SwiGluExpertBank`) + [`SharedExpertBranch`] (parallel aux-stream capable!).
//! 6. [`UniversalMoeBlock`] (`impl PortModule`): composes all 5 SPIs cleanly.

mod router;
mod block;

pub use router::{
    AffinityKind, AuxLossFreeBiasState, IdentityProjector, LatentBottleneckProjector,
    MoeBalancePolicy, MoeDispatchPolicy, MoeRoutingPlan, MoeRoutingTelemetry, MoeTokenProjector,
    RoutingSelection, TokenDropPolicy, UniversalMoeRouter,
};
pub use block::{
    SharedExpertBranch, SwiGluExpert, SwiGluExpertBank, UniversalMoeBlock, UniversalMoeConfig,
};
