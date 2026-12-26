//! Bidirectional Weight & Tensor Layout Translator (`WeightTranslator`) for the SynOP Hub.
//!
//! Converts canonical SynOP parameter tensors (`OutIn` linear weights, `Oihw` Conv2d kernels,
//! unfused Q/K/V projections, canonical RoPE layout) across PyTorch, HuggingFace `transformers`,
//! JAX (`flax.linen` / `flax.nnx` / pure JAX), and SynOP Rust/Python dialects, with exact
//! overflow-checked layout algebra and executable Python safetensors remapping script emission.
//!
//! Strictly `#![forbid(unsafe_code)]`, zero external crates, zero `.unwrap()`/`.expect()` in
//! production paths, and zero `partial_cmp`.

mod algebra;
mod plan;
mod remap;

#[cfg(test)]
mod tests;

use std::collections::BTreeMap;

/// Named concrete `f32` tensor map (`name -> (shape, flat_data)`).
pub type TensorMap = BTreeMap<String, (Vec<i64>, Vec<f32>)>;

pub use algebra::{
    fuse_qkv_f32, rope_half_to_interleaved_f32, rope_interleaved_to_half_f32, split_fused_qkv_f32,
    transpose_2d_f32, transpose_hwio_to_oihw_f32, transpose_oihw_to_hwio_f32,
};
pub use plan::{WeightRemapEntry, WeightRemapPlan, WeightTransform, WeightTranslator};
pub use remap::{apply_remap_plan, build_remap_plan};
