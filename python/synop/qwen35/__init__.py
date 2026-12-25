"""Zero-NumPy Python API for SynOP's native Rust Qwen3.5-4B Hybrid Serving Engine
(`TurboQuant × PagedAttention` + `Gated DeltaNet` + `Vision` + `MTP`).
"""

from synop.qwen35.engine import (
    HYBRID_KV_MODES,
    Qwen35Engine,
    qwen35_causal_conv1d_silu,
    qwen35_gated_deltanet_recurrence,
    qwen35_partial_mrope,
    qwen35_rmsnorm_gated,
    qwen35_rmsnorm_zero_centered,
    turboquant_allocate_kv,
    turboquant_dequantize_slots,
    turboquant_paged_attention_splitk,
    turboquant_paged_kv_scatter,
)

__all__ = [
    "HYBRID_KV_MODES",
    "Qwen35Engine",
    "turboquant_allocate_kv",
    "turboquant_paged_kv_scatter",
    "turboquant_paged_attention_splitk",
    "turboquant_dequantize_slots",
    "qwen35_rmsnorm_zero_centered",
    "qwen35_rmsnorm_gated",
    "qwen35_partial_mrope",
    "qwen35_causal_conv1d_silu",
    "qwen35_gated_deltanet_recurrence",
]
