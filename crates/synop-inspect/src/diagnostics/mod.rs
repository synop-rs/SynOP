//! Unified Training & Numerical Diagnostics Suite (`DiagnosticsSuite`, `DiagnosticsSnapshot`)
//! and Zero-Dependency RFC 8259 JSON / GitHub-Flavored Markdown / Self-Contained Interactive
//! HTML Dashboard Exporters.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in
//! production paths, and `f64::total_cmp` for all float ordering.

mod export_html;
mod export_json;
mod export_markdown;
mod snapshot;

#[cfg(test)]
mod tests;

pub use snapshot::{
    DiagnosticsSnapshot, DiagnosticsSuite, GradCheckSummary, JacobianLayerSummary,
    NormLayerSummary,
};
