"""Zero-NumPy Python API for SynOP's model-agnostic composable serving primitives:
- Orthogonal `AttentionExecutionMode` (`flash`, `paged`, `sink`, `paged_sink`, `cascade_paged`)
  × `KvCompressionCodec` (`f32`, `int8`, `fp8_e4m3`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`, `tq4_fast`, `tq4_qjl`)
- Standalone layout-agnostic TurboQuant codec, FlashAttention, Attention Sink, and PagedAttention Split-K
- Model-agnostic hybrid sequence primitives (Zero-Centered/Gated RMSNorm, Partial MRoPE, Causal Conv1d, Gated DeltaNet)
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

from synop._core import Tensor as _CoreTensor
from synop._core import compute as _compute
from synop._core import serve as _serve

ComposableKvCache = _serve.ComposableKvCache
list_serving_combinations = _serve.list_serving_combinations


def recurrent_kv_effective_slots(mode: str, max_loops: int) -> int:
    return int(_serve.recurrent_kv_effective_slots(mode, int(max_loops)))


def turboquant_quantize_kv(
    k_new: _CoreTensor,
    v_new: _CoreTensor,
    *,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    return _compute.turboquant_quantize_kv(
        k_new, v_new, int(bits_k), int(bits_v), bool(enable_qjl_k), int(layer_idx)
    )


def turboquant_dequantize_kv(
    k_tq: Dict[str, Any],
    v_tq: Dict[str, Any],
    *,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.turboquant_dequantize_kv(
        k_tq, v_tq, int(bits_k), int(bits_v), bool(enable_qjl_k), int(layer_idx)
    )


def turboquant_flash_attention(
    q: _CoreTensor,
    k_tq: Dict[str, Any],
    v_tq: Dict[str, Any],
    *,
    is_causal: bool = True,
    scale: Optional[float] = None,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.turboquant_flash_attention(
        q, k_tq, v_tq, bool(is_causal), scale, int(bits_k), int(bits_v), bool(enable_qjl_k), int(layer_idx)
    )


def turboquant_sink_attention(
    q: _CoreTensor,
    k_sink_fp32: _CoreTensor,
    v_sink_fp32: _CoreTensor,
    k_win_tq: Dict[str, Any],
    v_win_tq: Dict[str, Any],
    *,
    scale: Optional[float] = None,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.turboquant_sink_attention(
        q, k_sink_fp32, v_sink_fp32, k_win_tq, v_win_tq,
        scale, int(bits_k), int(bits_v), bool(enable_qjl_k), int(layer_idx),
    )


def attention_sink_decode(
    q: _CoreTensor,
    k_sink: _CoreTensor,
    v_sink: _CoreTensor,
    k_win: _CoreTensor,
    v_win: _CoreTensor,
    *,
    scale: Optional[float] = None,
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.attention_sink_decode(q, k_sink, v_sink, k_win, v_win, scale)


def turboquant_allocate_kv(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
    device: Any = None,
) -> Dict[str, Any]:
    return _compute.turboquant_allocate_kv(
        int(num_blocks), int(block_size), int(num_kv_heads), int(head_dim),
        int(bits_k), int(bits_v), bool(enable_qjl_k), int(layer_idx), device,
    )


def turboquant_paged_kv_scatter(
    k_new: _CoreTensor,
    v_new: _CoreTensor,
    slot_mapping: _CoreTensor,
    k_packed: _CoreTensor,
    v_packed: _CoreTensor,
    k_norms: _CoreTensor,
    v_norms: _CoreTensor,
    *,
    k_qjl_signs: Optional[_CoreTensor] = None,
    k_qjl_gammas: Optional[_CoreTensor] = None,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> None:
    _compute.turboquant_paged_kv_scatter(
        k_new, v_new, slot_mapping, k_packed, v_packed, k_norms, v_norms,
        k_qjl_signs, k_qjl_gammas, int(bits_k), int(bits_v), bool(enable_qjl_k), int(layer_idx),
    )


def turboquant_paged_attention_splitk(
    q: _CoreTensor,
    k_packed: _CoreTensor,
    v_packed: _CoreTensor,
    k_norms: _CoreTensor,
    v_norms: _CoreTensor,
    block_tables: _CoreTensor,
    context_lens: _CoreTensor,
    *,
    k_qjl_signs: Optional[_CoreTensor] = None,
    k_qjl_gammas: Optional[_CoreTensor] = None,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
    num_splits: int = 1,
    scale: Optional[float] = None,
    sliding_window: Optional[int] = None,
    num_sink_tokens: int = 0,
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.turboquant_paged_attention_splitk(
        q, k_packed, v_packed, k_norms, v_norms, block_tables, context_lens,
        k_qjl_signs, k_qjl_gammas, int(bits_k), int(bits_v), bool(enable_qjl_k),
        int(layer_idx), int(num_splits), scale, sliding_window, int(num_sink_tokens),
    )


def rmsnorm_zero_centered(x: _CoreTensor, weight: _CoreTensor, eps: float = 1e-6) -> _CoreTensor:
    return _compute.rmsnorm_zero_centered(x, weight, float(eps))


def rmsnorm_gated(
    x: _CoreTensor, gate: _CoreTensor, weight: _CoreTensor, eps: float = 1e-6
) -> _CoreTensor:
    return _compute.rmsnorm_gated(x, gate, weight, float(eps))


def partial_mrope(
    q: _CoreTensor,
    k: _CoreTensor,
    pos_thw: _CoreTensor,
    *,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    mrope_section: Sequence[int] = (11, 11, 10),
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.partial_mrope(
        q, k, pos_thw, int(rotary_dim), float(rope_theta), tuple(int(v) for v in mrope_section)
    )


def causal_conv1d_silu(
    x: _CoreTensor, weight: _CoreTensor, conv_state: _CoreTensor
) -> _CoreTensor:
    return _compute.causal_conv1d_silu(x, weight, conv_state)


def gated_deltanet_recurrence(
    q: _CoreTensor,
    k: _CoreTensor,
    v: _CoreTensor,
    a: _CoreTensor,
    b: _CoreTensor,
    a_log: _CoreTensor,
    dt_bias: _CoreTensor,
    state: _CoreTensor,
) -> _CoreTensor:
    return _compute.gated_deltanet_recurrence(q, k, v, a, b, a_log, dt_bias, state)


def gated_deltaproduct_recurrence(
    q: _CoreTensor,
    k: _CoreTensor,
    v: _CoreTensor,
    a: _CoreTensor,
    b: _CoreTensor,
    a_log: _CoreTensor,
    dt_bias: _CoreTensor,
    state: _CoreTensor,
    allow_neg_eigval: bool = True,
) -> _CoreTensor:
    return _compute.gated_deltaproduct_recurrence(
        q, k, v, a, b, a_log, dt_bias, state, allow_neg_eigval=bool(allow_neg_eigval)
    )


def adaln_rmsnorm(
    x: _CoreTensor,
    weight: _CoreTensor,
    scale: _CoreTensor,
    shift: _CoreTensor,
    eps: float = 1e-5,
) -> _CoreTensor:
    return _compute.adaln_rmsnorm(x, weight, scale, shift, eps=float(eps))


def adaptive_delta_state_update(
    state: _CoreTensor,
    proposal: _CoreTensor,
    gate_logits: _CoreTensor,
    base_alpha_raw: _CoreTensor,
) -> _CoreTensor:
    return _compute.adaptive_delta_state_update(state, proposal, gate_logits, base_alpha_raw)


def embedding_gather_f32(table: _CoreTensor, ids: _CoreTensor) -> _CoreTensor:
    return _compute.embedding_gather_f32(table, ids)


__all__ = [
    "ComposableKvCache",
    "list_serving_combinations",
    "recurrent_kv_effective_slots",
    "turboquant_quantize_kv",
    "turboquant_dequantize_kv",
    "turboquant_flash_attention",
    "turboquant_sink_attention",
    "attention_sink_decode",
    "turboquant_allocate_kv",
    "turboquant_paged_kv_scatter",
    "turboquant_paged_attention_splitk",
    "rmsnorm_zero_centered",
    "rmsnorm_gated",
    "adaln_rmsnorm",
    "adaptive_delta_state_update",
    "partial_mrope",
    "causal_conv1d_silu",
    "gated_deltanet_recurrence",
    "gated_deltaproduct_recurrence",
    "embedding_gather_f32",
]
