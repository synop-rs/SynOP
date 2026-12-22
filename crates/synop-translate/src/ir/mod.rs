//! Central SynOP Canonical Model IR (`SynopCanonicalModel`) — the mandatory hub
//! through which PyTorch, HuggingFace `transformers`, JAX (`flax.linen` / `flax.nnx`),
//! and SynOP Rust/Python models pass for purification, weight normalization, live
//! numerical certification, and multi-target code projection.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()` in production paths.

mod deserialize;
mod params;
mod serialize;
mod types;

pub(crate) use deserialize::{parse_json, JsonVal};
pub(crate) use serialize::{json_f64, json_str};
pub use types::{
    CanonicalDType, FrameworkDialect, GraphOp, IrNode, LayerKind, LayerSpec, ParamRole, ParamSpec,
    RewriteRecord, SynopCanonicalModel, TensorLayout, TensorPort, TranslateError, TranslateResult,
    CANONICAL_IR_SCHEMA_VERSION,
};
