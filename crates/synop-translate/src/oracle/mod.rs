//! Live Pure-Rust CPU Golden Oracle (`HubOracle`) & Numerical Equivalence Verifier
//! (`EquivalenceVerifier`) for the SynOP Hub.
//!
//! Provides deterministic `PhiloxRng` parameter initialization, live `f64`-accumulated
//! canonical IR forward execution (`Linear`, `RmsNorm`, `LayerNorm`, `SwiGluMlp`, `GeluMlp`,
//! `Dropout`, and pure SSA graph ops), cross-framework numerical equivalence checking,
//! and multi-batch hub certification backed by `synop_inspect::NormChecker` and
//! `synop_inspect::GradientChecker`.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in
//! production paths, and zero `partial_cmp`.

mod certify;
mod exec;
mod init;
mod ops;

#[cfg(test)]
mod tests;

use core::fmt::Write as _;
use std::collections::BTreeMap;

use crate::ir::{json_f64, json_str, SynopCanonicalModel, TranslateResult};

pub use certify::{certify_model_hub, verify_numerical_equivalence};
pub use exec::execute_canonical_f32;
pub use init::init_deterministic_params;

/// Numerical equivalence comparison summary between two framework output buffers.
#[derive(Debug, Clone, PartialEq)]
pub struct EquivalenceReport {
    pub passed: bool,
    pub num_elements: usize,
    pub max_abs_err: f64,
    pub max_rel_err: f64,
    pub cosine_similarity: f64,
    pub non_finite_count: usize,
}

impl EquivalenceReport {
    /// Serializes this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"passed\":{},\"num_elements\":{},\"max_abs_err\":{},\"max_rel_err\":{},\"cosine_similarity\":{},\"non_finite_count\":{}}}",
            self.passed,
            self.num_elements,
            json_f64(self.max_abs_err),
            json_f64(self.max_rel_err),
            json_f64(self.cosine_similarity),
            self.non_finite_count
        )
    }
}

/// Comprehensive hub certification report spanning multi-batch forward execution,
/// parameter & activation norm health (`NormChecker`), and higher-order finite-difference
/// gradient consistency (`GradientChecker`).
#[derive(Debug, Clone, PartialEq)]
pub struct HubCertificationReport {
    pub model_name: String,
    pub dims_tested: Vec<usize>,
    pub all_finite: bool,
    pub grad_check_passed: bool,
    pub grad_max_rel_err: f64,
    pub norm_has_critical: bool,
    pub output_l2_by_dim: Vec<(usize, f64)>,
}

impl HubCertificationReport {
    /// Returns `true` when all finiteness, gradient, and norm health gates passed.
    pub fn is_certified(&self) -> bool {
        !self.dims_tested.is_empty()
            && self.all_finite
            && self.grad_check_passed
            && !self.norm_has_critical
    }

    /// Serializes this report to strict RFC 8259 JSON.
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(256);
        let _ = write!(
            out,
            "{{\"model_name\":{},\"dims_tested\":[",
            json_str(&self.model_name)
        );
        for (i, d) in self.dims_tested.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{d}");
        }
        let _ = write!(
            out,
            "],\"all_finite\":{},\"grad_check_passed\":{},\"grad_max_rel_err\":{},\"norm_has_critical\":{},\"output_l2_by_dim\":[",
            self.all_finite,
            self.grad_check_passed,
            json_f64(self.grad_max_rel_err),
            self.norm_has_critical,
        );
        for (i, (dim, l2)) in self.output_l2_by_dim.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"dim\":{dim},\"l2\":{}}}", json_f64(*l2));
        }
        out.push_str("]}");
        out
    }
}

/// Facade namespace for the live canonical CPU golden oracle and hub certification pipeline.
#[derive(Debug, Clone, Copy, Default)]
pub struct HubOracle;

impl HubOracle {
    /// Deterministically initializes every canonical parameter of `model` via `PhiloxRng`.
    pub fn init_deterministic_params(
        model: &SynopCanonicalModel,
        seed: u64,
    ) -> BTreeMap<String, Vec<f32>> {
        init_deterministic_params(model, seed)
    }

    /// Executes `model` in pure Rust (`f64` accumulation -> `f32` output) for `batch_size`.
    pub fn execute_canonical_f32(
        model: &SynopCanonicalModel,
        params: &BTreeMap<String, Vec<f32>>,
        input_data: &[f32],
        batch_size: usize,
    ) -> TranslateResult<Vec<f32>> {
        execute_canonical_f32(model, params, input_data, batch_size)
    }

    /// Certifies `model` across `batch_dims` with `NormChecker` and `GradientChecker`.
    pub fn certify_model_hub(
        model: &SynopCanonicalModel,
        batch_dims: &[usize],
        seed: u64,
    ) -> TranslateResult<HubCertificationReport> {
        certify_model_hub(model, batch_dims, seed)
    }
}

/// Facade namespace for cross-framework numerical equivalence verification.
#[derive(Debug, Clone, Copy, Default)]
pub struct EquivalenceVerifier;

impl EquivalenceVerifier {
    /// Compares `source_out` and `target_out` elementwise against `(rtol, atol)` and cosine similarity.
    pub fn verify_numerical_equivalence(
        source_out: &[f32],
        target_out: &[f32],
        rtol: f64,
        atol: f64,
    ) -> TranslateResult<EquivalenceReport> {
        verify_numerical_equivalence(source_out, target_out, rtol, atol)
    }
}
