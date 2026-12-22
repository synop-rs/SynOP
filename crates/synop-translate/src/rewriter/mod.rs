//! SynOP Central Hub Surgical Source-to-Source Rewrite Registry (`RewriteRegistry`).
//!
//! Single Source of Truth (SSOT) for hybrid source rewriting when a user model contains
//! complex dynamic control flow (`if`, `for`, `while`, KV-cache branching, MoE routing,
//! tuple/dict returns) that should be preserved structurally rather than flattened into
//! a static graph.
//!
//! Strictly enforces the Hub-and-Spoke architecture (`N -> SynOP CanonicalOpKey -> N`):
//! every source framework symbol and keyword argument is first normalized into a
//! canonical SynOP key, then projected to any of the 7 target dialects.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()` in production paths.

#![forbid(unsafe_code)]

mod registry;
mod rules;
mod types;

#[cfg(test)]
mod tests;

pub use types::{
    CallStyle, CanonicalOpKey, DialectPreamble, KwargProjection, RewriteRegistry,
    TargetRewriteRule, ALL_CANONICAL_REWRITE_OPS,
};
