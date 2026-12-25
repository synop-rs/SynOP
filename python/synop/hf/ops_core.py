"""Pure-SynOP core compute operators: linear, matmul, embedding, math, activations, reductions."""

from __future__ import annotations

from typing import Any, Optional

from synop import _core
from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.bridge import (
    _as_f32_if_needed,
    _cast_back,
    _norm_dim,
    _synop_scalar_tensor,
)


def _synop_linear(x: SynopTensor, w: SynopTensor, bias: Optional[SynopTensor]) -> SynopTensor:
    x_shape = list(x.shape)
    w_shape = list(w.shape)
    x32, x_dt = _as_f32_if_needed(x, allow_half=True)
    w32, _ = _as_f32_if_needed(w, allow_half=True)
    b32 = None
    if bias is not None:
        b32, _ = _as_f32_if_needed(bias, allow_half=True)
    if str(x32.dtype) != str(w32.dtype):
        x32 = x32.cast("float32")
        w32 = w32.cast("float32")
        if b32 is not None:
            b32 = b32.cast("float32")
    elif b32 is not None and str(b32.dtype) != str(x32.dtype):
        b32 = b32.cast(str(x32.dtype))

    in_f = w_shape[1]
    out_f = w_shape[0]
    if len(x_shape) == 1:
        x2d = x32.reshape([1, in_f])
        y = _compute.matmul_epilogue(x2d, w32, True, b32, "none")
        y = y.reshape([out_f])
    elif len(x_shape) == 2:
        y = _compute.matmul_epilogue(x32, w32, True, b32, "none")
    else:
        lead = 1
        for d in x_shape[:-1]:
            lead *= int(d)
        x2d = x32.reshape([lead, in_f])
        y = _compute.matmul_epilogue(x2d, w32, True, b32, "none")
        y = y.reshape(x_shape[:-1] + [out_f])
    return _cast_back(y, x_dt)


def _synop_matmul(a: SynopTensor, b: SynopTensor) -> SynopTensor:
    a_shape = [int(d) for d in a.shape]
    b_shape = [int(d) for d in b.shape]
    a32, a_dt = _as_f32_if_needed(a, allow_half=True)
    b32, _ = _as_f32_if_needed(b, allow_half=True)
    if str(a32.dtype) != str(b32.dtype):
        a32 = a32.cast("float32")
        b32 = b32.cast("float32")

    if len(a_shape) == 1 and len(b_shape) == 1:
        y = _compute.matmul(a32.reshape([1, a_shape[0]]), b32.reshape([b_shape[0], 1]), False)
        return _cast_back(y.reshape([1]), a_dt)
    if len(a_shape) == 1 and len(b_shape) >= 2:
        a_u = a32.reshape([1, a_shape[0]])
        y = _synop_matmul(a_u, b32)
        out_shape = [int(d) for d in y.shape]
        del out_shape[-2]
        return _cast_back(y.reshape(out_shape if out_shape else [1]), a_dt)
    if len(a_shape) >= 2 and len(b_shape) == 1:
        b_u = b32.reshape([b_shape[0], 1])
        y = _synop_matmul(a32, b_u)
        out_shape = [int(d) for d in y.shape][:-1]
        return _cast_back(y.reshape(out_shape if out_shape else [1]), a_dt)
    if len(a_shape) == 2 and len(b_shape) == 2:
        return _cast_back(_compute.matmul(a32, b32, False), a_dt)
    if len(a_shape) > 2 and len(b_shape) == 2:
        lead = 1
        for d in a_shape[:-1]:
            lead *= d
        y = _compute.matmul(a32.reshape([lead, a_shape[-1]]), b32, False)
        return _cast_back(y.reshape(a_shape[:-1] + [b_shape[1]]), a_dt)

    a_batch = a_shape[:-2]
    b_batch = b_shape[:-2]
    m, k = a_shape[-2], a_shape[-1]
    k2, n = b_shape[-2], b_shape[-1]
    assert k == k2, f"matmul shape mismatch: {a_shape} vs {b_shape}"
    max_b = max(len(a_batch), len(b_batch))
    a_pad = [1] * (max_b - len(a_batch)) + a_batch
    b_pad = [1] * (max_b - len(b_batch)) + b_batch
    out_batch = [max(x, y) for x, y in zip(a_pad, b_pad)]
    a_exp = a32.reshape(a_pad + [m, k]).expand(out_batch + [m, k]).contiguous()
    b_exp = b32.reshape(b_pad + [k, n]).expand(out_batch + [k, n]).contiguous()
    batch_flat = 1
    for d in out_batch:
        batch_flat *= d
    y = _core.bmm(a_exp.reshape([batch_flat, m, k]), b_exp.reshape([batch_flat, k, n]))
    return _cast_back(y.reshape(out_batch + [m, n]), a_dt)


def _synop_embedding(indices: SynopTensor, weight: SynopTensor, padding_idx: Optional[int] = None) -> SynopTensor:
    idx_shape = [int(d) for d in indices.shape]
    emb_dim = int(weight.shape[1])
    flat_n = 1
    for d in idx_shape:
        flat_n *= d
    idx_u32 = indices.reshape([flat_n]).cast("uint32")
    out = _core.index_select(weight, 0, idx_u32)
    return out.reshape(idx_shape + [emb_dim])


def _synop_binary(a: SynopTensor, b: SynopTensor, op: str) -> SynopTensor:
    a32, a_dt = _as_f32_if_needed(a, allow_half=True)
    b32, _ = _as_f32_if_needed(b, allow_half=True)
    if str(a32.dtype) != str(b32.dtype):
        a32 = a32.cast("float32")
        b32 = b32.cast("float32")
    try:
        out = _compute.binary_broadcast(a32, b32, op)
    except Exception:
        out = _compute.binary_broadcast(a32.cast("float32"), b32.cast("float32"), op)
    return _cast_back(out, a_dt)


def _synop_unary(x: SynopTensor, op: str, p1: float = 0.0, p2: float = 0.0) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    out = _compute.unary_math(x32, op, float(p1), float(p2))
    return _cast_back(out, x_dt)


def _synop_activation(x: SynopTensor, kind: str, alpha: float = 0.0) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    out = _compute.activation(x32, kind, float(alpha))
    return _cast_back(out, x_dt)


def _synop_reduce(x: SynopTensor, kind: str, dim: Any, keepdim: bool) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    rank = len(x32.shape)
    if dim is None:
        out = x32.sum(None, bool(keepdim)) if kind == "sum" else x32.mean(None, bool(keepdim))
        return _cast_back(out, x_dt)
    if isinstance(dim, int):
        d = _norm_dim(dim, rank)
        out = x32.sum(d, bool(keepdim)) if kind == "sum" else x32.mean(d, bool(keepdim))
        return _cast_back(out, x_dt)
    dims = sorted({_norm_dim(int(d), rank) for d in dim}, reverse=True)
    cur = x32
    for d in dims:
        cur = cur.sum(d, bool(keepdim)) if kind == "sum" else cur.mean(d, bool(keepdim))
    return _cast_back(cur, x_dt)


def _synop_softplus(x: SynopTensor, beta: float = 1.0, threshold: float = 20.0) -> SynopTensor:
    """Numerically stable GPU-native Softplus: relu(bx) + log(1 + exp(-|bx|)) / beta."""
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    b = float(beta)
    bx = _compute.binary_broadcast(x32, _synop_scalar_tensor(b, x32), "mul") if b != 1.0 else x32
    pos = _compute.activation(bx, "relu", 0.0)
    neg_abs = _compute.unary_math(_compute.unary_math(bx, "abs", 0.0, 0.0), "neg", 0.0, 0.0)
    one = _synop_scalar_tensor(1.0, x32)
    tail = _compute.unary_math(
        _compute.binary_broadcast(one, _compute.unary_math(neg_abs, "exp", 0.0, 0.0), "add"),
        "log",
        0.0,
        0.0,
    )
    sp = _compute.binary_broadcast(pos, tail, "add")
    if b != 1.0:
        sp = _compute.binary_broadcast(sp, _synop_scalar_tensor(1.0 / b, x32), "mul")
    return _cast_back(sp, x_dt)


def _synop_mish(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    sp = _synop_softplus(x32, 1.0, 20.0)
    th = _compute.activation(sp, "tanh", 0.0)
    return _cast_back(_compute.binary_broadcast(x32, th, "mul"), x_dt)


def _synop_hardsigmoid(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    shifted = _compute.binary_broadcast(x32, _synop_scalar_tensor(3.0, x32), "add")
    clamped = _compute.unary_math(shifted, "clamp", 0.0, 6.0)
    out = _compute.binary_broadcast(clamped, _synop_scalar_tensor(1.0 / 6.0, x32), "mul")
    return _cast_back(out, x_dt)


def _synop_hardswish(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    gate = _synop_hardsigmoid(x32)
    return _cast_back(_compute.binary_broadcast(x32, gate, "mul"), x_dt)


def _synop_glu(x: SynopTensor, dim: int = -1) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    d = _norm_dim(int(dim), len(x32.shape))
    a, b = x32.chunk(2, d)
    sig = _compute.activation(b.contiguous(), "sigmoid", 0.0)
    return _cast_back(_compute.binary_broadcast(a.contiguous(), sig, "mul"), x_dt)


__all__ = [
    "_synop_activation",
    "_synop_binary",
    "_synop_embedding",
    "_synop_glu",
    "_synop_hardsigmoid",
    "_synop_hardswish",
    "_synop_linear",
    "_synop_matmul",
    "_synop_mish",
    "_synop_reduce",
    "_synop_softplus",
    "_synop_unary",
]
