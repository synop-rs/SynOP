//! Multi-target `CodeEmitter` projecting a single verified `SynopCanonicalModel`
//! into clean, self-contained, runnable code for all 7 target dialects:
//! 1. `FrameworkDialect::SynopRust` (pure Rust using `synop_nn` / `synop_compute`)
//! 2. `FrameworkDialect::SynopPython` (SynOP Python using `synop.nn` / `synop.compute`)
//! 3. `FrameworkDialect::PyTorch` (`torch.nn.Module`)
//! 4. `FrameworkDialect::HuggingFace` (`PretrainedConfig` + `PreTrainedModel` + `config.json`)
//! 5. `FrameworkDialect::JaxFlaxLinen` (`flax.linen.Module` + `jax.numpy` + `jax.nn`)
//! 6. `FrameworkDialect::JaxFlaxNnx` (`flax.nnx.Module` + `nnx.Rngs`)
//! 7. `FrameworkDialect::JaxPure` (pure functional `jax.numpy` `init_params` + `apply`)
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()`
//! in production paths, and zero `partial_cmp`.

mod helpers;
mod huggingface;
mod jax_linen;
mod jax_nnx;
mod jax_pure;
mod jax_pure_helpers;
mod jax_shared;
mod pytorch;
mod synop_python;
mod synop_rust;
mod synop_rust_helpers;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

use crate::ir::{FrameworkDialect, SynopCanonicalModel, TranslateError, TranslateResult};

use self::huggingface::emit_huggingface;
use self::jax_linen::emit_jax_flax_linen;
use self::jax_nnx::emit_jax_flax_nnx;
use self::jax_pure::emit_jax_pure;
use self::pytorch::emit_pytorch;
use self::synop_python::emit_synop_python;
use self::synop_rust::emit_synop_rust;

/// All 7 target framework dialects supported by [`CodeEmitter`].
pub const ALL_TARGET_DIALECTS: [FrameworkDialect; 7] = [
    FrameworkDialect::SynopRust,
    FrameworkDialect::SynopPython,
    FrameworkDialect::PyTorch,
    FrameworkDialect::HuggingFace,
    FrameworkDialect::JaxFlaxLinen,
    FrameworkDialect::JaxFlaxNnx,
    FrameworkDialect::JaxPure,
];

/// Generated source artifact for a single target framework dialect.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EmittedArtifact {
    pub model_name: String,
    pub source_dialect: FrameworkDialect,
    pub target_dialect: FrameworkDialect,
    pub code: String,
    /// Companion files emitted alongside `code` (e.g. `"config.json"` for HuggingFace).
    pub extra_files: BTreeMap<String, String>,
    /// Non-fatal diagnostics (e.g. `Custom` layers/ops emitted as commented hooks).
    pub warnings: Vec<String>,
}

/// Multi-target code projector weaving a single [`SynopCanonicalModel`] into every
/// supported ML framework dialect.
#[derive(Debug, Default, Clone, Copy)]
pub struct CodeEmitter;

impl CodeEmitter {
    /// Emits runnable code for `target` from a canonical `model`.
    pub fn emit(
        model: &SynopCanonicalModel,
        target: FrameworkDialect,
    ) -> TranslateResult<EmittedArtifact> {
        if model.name.trim().is_empty() {
            return Err(TranslateError::InvalidArgument(
                "SynopCanonicalModel::name must not be empty".to_owned(),
            ));
        }
        match target {
            FrameworkDialect::SynopRust => emit_synop_rust(model),
            FrameworkDialect::SynopPython => emit_synop_python(model),
            FrameworkDialect::PyTorch => emit_pytorch(model),
            FrameworkDialect::HuggingFace => emit_huggingface(model),
            FrameworkDialect::JaxFlaxLinen => emit_jax_flax_linen(model),
            FrameworkDialect::JaxFlaxNnx => emit_jax_flax_nnx(model),
            FrameworkDialect::JaxPure => emit_jax_pure(model),
        }
    }

    /// Projects ONE central [`SynopCanonicalModel`] to ALL 7 target dialects at once.
    pub fn emit_all(
        model: &SynopCanonicalModel,
    ) -> TranslateResult<BTreeMap<FrameworkDialect, EmittedArtifact>> {
        let mut out = BTreeMap::new();
        for dialect in ALL_TARGET_DIALECTS {
            let artifact = Self::emit(model, dialect)?;
            out.insert(dialect, artifact);
        }
        Ok(out)
    }
}
