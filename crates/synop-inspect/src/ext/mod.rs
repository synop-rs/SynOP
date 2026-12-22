//! Classes `151`–`154` — Higher-Order Curvature (`HessianSpectrumProbe`), Activation Welford &
//! SmoothQuant Equalization, Representation Similarity (`Linear CKA`, `Orthogonal Procrustes`,
//! `Cross-Layer Cosine`), N-Shadow O(1) SQNR (`QuantSensitivityForensics` using all 26
//! `synop-dtype::QuantBlockRegistry` codecs), Domain Forensics (Attention/MoE/SNN), and
//! `0-E0191` `AnalyzerPlugin` Registry.

mod domain_forensics;
mod probes;
mod quant_forensics;

pub use domain_forensics::{
    analyze_attention_weights, analyze_logit_entropy, analyze_moe_routing, analyze_spike_rates,
    AttentionForensics, LogitEntropyConfig, LogitEntropyForensics, MoeRoutingForensics,
    SpikeForensics,
};
pub use probes::{
    ActivationDistributionProbe, ActivationStatsRecord, AnalyzerPlugin, AnalyzerPluginId,
    ChannelEqualizationPlan, HessianSpectrumProbe, HessianSpectrumReport, PluginRegistry,
    RepresentationSimilarityProbe,
};
pub use quant_forensics::{
    CustomQuantMetrics, LayerQuantMetrics, QuantPathRecommendation, QuantRecommendationReport,
    QuantSensitivityForensics,
};
