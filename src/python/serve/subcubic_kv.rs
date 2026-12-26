//! PyO3 bindings for Layer 5 SubCubic-LLM (`arXiv:2612.40290`) KV↔I^W dyadic eviction scheduling
//! (`synop._core.serve`).

use pyo3::prelude::*;

use synop_serve::dyadic_eviction_order;

#[pyfunction(name = "subcubic_dyadic_eviction_order")]
#[pyo3(signature = (num_groups))]
pub(super) fn py_subcubic_dyadic_eviction_order(num_groups: usize) -> Vec<usize> {
    dyadic_eviction_order(num_groups)
}
