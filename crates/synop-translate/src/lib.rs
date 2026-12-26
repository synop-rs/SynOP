//! # `synop-translate` (Interop Axis 1: SynOP Central Hub Transpiler & Equivalence Oracle)
//!
//! Strictly downward DAG (`0` upward dep from L0–L4, `#![forbid(unsafe_code)]`, `0` external crates).
//! Every external framework (`PyTorch`, `HuggingFace transformers`, `JAX / Flax Linen & NNX`,
//! `Pure JAX`) passes **through the SynOP Central Hub (`SynopCanonicalModel`)** so that:
//! - In-place mutations are purified into functional SSA (`DialectVerifier`)
//! - Stateful RNG calls are lifted into deterministic keyed `PhiloxRng` / `PRNGKey`
//! - Causal mask safety (`MaskSafe` -> `Finite`) is verified
//! - Weights are normalized into SynOP canonical layouts (`OutIn`, `Oihw`, unfused Q/K/V) and
//!   projected to any target layout (`InOut`, `Hwio`, fused QKV, RoPE permutation) via `WeightTranslator`
//! - Live numerical execution & `synop-inspect` (`GradientChecker` + `NormChecker`) certify the model
//!   before `CodeEmitter` weaves it into any of the 7 target dialects.

#![forbid(unsafe_code)]

pub mod emitter;
pub mod hf_ingest;
pub mod ir;
pub mod oracle;
pub mod rewriter;
pub mod verifier;
pub mod weights;

use core::fmt::Write as _;
use std::collections::BTreeMap;

pub use emitter::{CodeEmitter, EmittedArtifact, ALL_TARGET_DIALECTS};
pub use hf_ingest::{
    ingest_hf_config_json, ingest_hf_config_json_with_max_layers, HfIngest,
    DEFAULT_MAX_EXPANDED_LAYERS, SUPPORTED_HF_FAMILIES,
};
pub use ir::{
    CanonicalDType, FrameworkDialect, GraphOp, IrNode, LayerKind, LayerSpec, ParamRole, ParamSpec,
    RewriteRecord, SynopCanonicalModel, TensorLayout, TensorPort, TranslateError, TranslateResult,
    CANONICAL_IR_SCHEMA_VERSION,
};
pub use oracle::{
    certify_model_hub, execute_canonical_f32, init_deterministic_params,
    verify_numerical_equivalence, EquivalenceReport, EquivalenceVerifier, HubCertificationReport,
    HubOracle,
};
pub use rewriter::{
    CallStyle, CanonicalOpKey, DialectPreamble, KwargProjection, RewriteRegistry,
    TargetRewriteRule, ALL_CANONICAL_REWRITE_OPS,
};
pub use verifier::{DialectVerifier, VerificationReport};
pub use weights::{
    apply_remap_plan, build_remap_plan, fuse_qkv_f32, rope_half_to_interleaved_f32,
    rope_interleaved_to_half_f32, split_fused_qkv_f32, transpose_2d_f32, transpose_hwio_to_oihw_f32,
    transpose_oihw_to_hwio_f32, WeightRemapEntry, WeightRemapPlan, WeightTransform,
    WeightTranslator,
};

/// Complete auditable receipt produced when weaving a model through the SynOP Central Hub.
#[derive(Debug, Clone)]
pub struct HubTranslationReceipt {
    pub canonical_model: SynopCanonicalModel,
    pub verification: VerificationReport,
    pub artifact: EmittedArtifact,
    pub weight_plan: WeightRemapPlan,
}

impl HubTranslationReceipt {
    /// Renders a concise Markdown migration summary.
    pub fn to_markdown(&self) -> String {
        let mut s = String::with_capacity(1024);
        let _ = writeln!(s, "# SynOP Central Hub Migration Receipt: `{}`", self.canonical_model.name);
        let _ = writeln!(s);
        let _ = writeln!(
            s,
            "- **Route**: `{}` → **SynOP Central Hub** → `{}`",
            self.canonical_model.source_dialect.as_str(),
            self.artifact.target_dialect.as_str()
        );
        let _ = writeln!(
            s,
            "- **Architecture**: `{}` | **Verified**: `{}` | **Op Coverage**: `{:.1}%` ({} known, {} custom)",
            self.canonical_model.architecture_family,
            self.verification.passed,
            self.verification.coverage_pct,
            self.verification.known_op_count,
            self.verification.custom_op_count,
        );
        let _ = writeln!(
            s,
            "- **Auto-Rewrites Applied**: `{}` | **Weight Entries**: `{}`",
            self.verification.rewrites_applied,
            self.weight_plan.entries.len(),
        );
        if !self.canonical_model.rewrites.is_empty() {
            let _ = writeln!(s, "\n## Automatic Purifications");
            for r in &self.canonical_model.rewrites {
                let _ = writeln!(s, "- `{}` @ `{}`: {}", r.kind, r.location, r.detail);
            }
        }
        if !self.artifact.warnings.is_empty() {
            let _ = writeln!(s, "\n## Warnings");
            for w in &self.artifact.warnings {
                let _ = writeln!(s, "- {w}");
            }
        }
        s
    }
}

/// Mapping from each target dialect to its emitted source artifact and weight remapping plan.
pub type DialectArtifactMap = BTreeMap<FrameworkDialect, (EmittedArtifact, WeightRemapPlan)>;

/// High-level SynOP Central Hub orchestrator: every cross-framework translation passes through
/// `SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `CodeEmitter`.
pub struct SynopTranslationHub;

impl SynopTranslationHub {
    /// Purifies & verifies `model` at the SynOP hub, builds the target `WeightRemapPlan`,
    /// and emits target code for `target`.
    pub fn transpile(
        mut model: SynopCanonicalModel,
        target: FrameworkDialect,
    ) -> TranslateResult<HubTranslationReceipt> {
        let verification = DialectVerifier::purify_and_verify(&mut model)?;
        if !verification.passed {
            return Err(TranslateError::VerificationFailed(format!(
                "model `{}` failed DialectVerifier ({} critical finding(s))",
                model.name,
                verification.critical_count()
            )));
        }
        let weight_plan = build_remap_plan(&model, target);
        let artifact = CodeEmitter::emit(&model, target)?;
        Ok(HubTranslationReceipt {
            canonical_model: model,
            verification,
            artifact,
            weight_plan,
        })
    }

    /// Ingests a HuggingFace `config.json` into the SynOP hub and projects it to `target`.
    pub fn transpile_hf_config(
        config_json: &str,
        target: FrameworkDialect,
        model_name_override: Option<&str>,
    ) -> TranslateResult<HubTranslationReceipt> {
        let model = ingest_hf_config_json(config_json, model_name_override)?;
        Self::transpile(model, target)
    }

    /// Purifies & verifies `model` once at the SynOP hub and weaves it to ALL 7 target dialects.
    pub fn weave_all(
        mut model: SynopCanonicalModel,
    ) -> TranslateResult<(
        SynopCanonicalModel,
        VerificationReport,
        DialectArtifactMap,
    )> {
        let verification = DialectVerifier::purify_and_verify(&mut model)?;
        if !verification.passed {
            return Err(TranslateError::VerificationFailed(format!(
                "model `{}` failed DialectVerifier ({} critical finding(s))",
                model.name,
                verification.critical_count()
            )));
        }
        let emitted = CodeEmitter::emit_all(&model)?;
        let mut out = BTreeMap::new();
        for (dialect, artifact) in emitted {
            let plan = build_remap_plan(&model, dialect);
            out.insert(dialect, (artifact, plan));
        }
        Ok((model, verification, out))
    }
}

#[cfg(test)]
mod hub_e2e_tests {
    use super::*;

    #[test]
    fn hf_llama_weaves_through_synop_hub_to_all_seven_dialects() {
        let cfg = r#"{
            "model_type": "llama",
            "architectures": ["LlamaForCausalLM"],
            "vocab_size": 256,
            "hidden_size": 32,
            "intermediate_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "rms_norm_eps": 1e-6,
            "rope_theta": 10000.0,
            "tie_word_embeddings": true
        }"#;
        let model = ingest_hf_config_json(cfg, Some("TinyLlamaHub")).expect("ingest");
        let (verified_model, ver, all) = SynopTranslationHub::weave_all(model).expect("weave_all");
        assert!(ver.passed);
        assert_eq!(all.len(), 7);
        assert!(verified_model.to_json().contains("TinyLlamaHub"));
        let roundtrip = SynopCanonicalModel::from_json(&verified_model.to_json()).expect("rt");
        assert_eq!(roundtrip.layers.len(), verified_model.layers.len());
        let (flax_art, flax_plan) = all.get(&FrameworkDialect::JaxFlaxLinen).expect("flax");
        assert!(flax_art.code.contains("flax.linen"));
        assert!(flax_plan
            .entries
            .iter()
            .any(|e| matches!(e.transform, WeightTransform::Transpose2d { .. })));
    }
}
