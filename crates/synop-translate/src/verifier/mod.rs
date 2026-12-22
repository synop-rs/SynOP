//! SynOP Hub Dialect Verifier & Functional SSA Purifier (`DialectVerifier`).
//!
//! Enforces strict canonical invariants across all frameworks orbiting the SynOP hub:
//! 1. Auto-purifies `GraphOp::InPlaceFlagged` mutations into pure functional SSA ops.
//! 2. Auto-lifts empty/stateful `GraphOp::RandomNormal` PRNG keys into deterministic Philox keys.
//! 3. Validates acyclic SSA def-before-use, unique layer/node/input IDs, and `CallLayer` resolution.
//! 4. Validates all layer hyperparameters (`dim > 0`, finite `eps > 0`, GQA divisibility, dropout `0 <= p < 1`, etc.).
//! 5. Tracks `MaskSafe` (`-inf`) taint propagation and Softmax purification across graph nodes.
//! 6. Synthesizes canonical parameter specs when absent and validates every `ParamSpec::tied_to` target.
//! 7. Surfaces every `Custom` layer/op explicitly as `SeverityLevel::Warn` and reports op coverage.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in production paths.

#![forbid(unsafe_code)]

mod hyperparams;
mod pass;

#[cfg(test)]
mod tests;

pub use pass::{DialectVerifier, VerificationReport};
