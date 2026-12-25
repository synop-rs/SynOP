"""Backward-compatible facade for `synop.hf` dispatch & pure-SynOP compute helpers."""

from __future__ import annotations

from synop.hf.bridge import (
    ReinterpretationStats,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
)
from synop.hf.dispatch import create_synop_dispatch_mode
from synop.hf.ops_core import (
    _synop_activation,
    _synop_binary,
    _synop_embedding,
    _synop_linear,
    _synop_matmul,
    _synop_reduce,
    _synop_unary,
)
from synop.hf.ops_norm_attn import (
    _synop_batchnorm,
    _synop_groupnorm,
    _synop_instancenorm,
    _synop_layernorm,
    _synop_mha_forward,
    _synop_norm,
    _synop_rmsnorm,
    _synop_sdpa,
    _synop_softmax,
    _synop_weight_norm,
)

__all__ = [
    "ReinterpretationStats",
    "create_synop_dispatch_mode",
]
