"""Indexing, scatter, histogram, search, and pairwise-distance long-tail operators."""

from __future__ import annotations

from typing import Any, Sequence, Tuple
from synop.l3_tensor_math import _nd as _syn

from synop.l3_tensor_math.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like


def index_put(tensor: Any, indices: Sequence[Any], values: Any, accumulate: bool = False):
    arr = _to_np(tensor).copy()
    idx = tuple(_to_np(i, dtype=_syn.int64) if not isinstance(i, slice) else i for i in indices)
    vals = _to_np(values, dtype=arr.dtype)
    if accumulate:
        _syn.add.at(arr, idx, vals)
    else:
        arr[idx] = vals
    return _wrap_like(arr, tensor)


def index_add(tensor: Any, dim: int, index: Any, source: Any, alpha: float = 1.0):
    arr = _to_np(tensor).copy()
    d = _normalize_dim(dim, arr.ndim)
    idx = _to_np(index, dtype=_syn.int64).reshape(-1)
    src = _to_np(source, dtype=arr.dtype)
    if alpha != 1.0:
        src = (src * alpha).astype(arr.dtype, copy=False)
    arr_t = _syn.moveaxis(arr, d, 0)
    src_t = _syn.moveaxis(src, d, 0)
    _syn.add.at(arr_t, idx, src_t)
    out = _syn.moveaxis(arr_t, 0, d)
    return _wrap_like(out, tensor)


def masked_scatter(tensor: Any, mask: Any, source: Any):
    arr = _to_np(tensor).copy()
    m = _to_np(mask, dtype=_syn.bool_)
    m = _syn.broadcast_to(m, arr.shape)
    src = _to_np(source, dtype=arr.dtype).reshape(-1)
    n_true = int(m.sum())
    if src.size < n_true:
        raise RuntimeError(f"masked_scatter: source has {src.size} elements, need {n_true}")
    arr[m] = src[:n_true]
    return _wrap_like(arr, tensor)


def take_along_dim(tensor: Any, indices: Any, dim: int | None = None):
    arr = _to_np(tensor)
    idx = _to_np(indices, dtype=_syn.int64)
    if dim is None:
        out = _syn.take(arr.reshape(-1), idx)
    else:
        d = _normalize_dim(dim, arr.ndim)
        out = _syn.take_along_axis(arr, idx, axis=d)
    return _wrap_like(out, tensor)


def bincount(tensor: Any, weights: Any | None = None, minlength: int = 0):
    arr = _to_np(tensor, dtype=_syn.int64).reshape(-1)
    w = None if weights is None else _to_np(weights, dtype=_syn.float64).reshape(-1)
    out = _syn.bincount(arr, weights=w, minlength=minlength)
    out = out.astype(_syn.float32 if w is not None else _syn.int64, copy=False)
    return _from_np(out, device=_tensor_device(tensor))


def histc(tensor: Any, bins: int = 100, min: float = 0.0, max: float = 0.0):
    arr = _to_np(tensor, dtype=_syn.float64).reshape(-1)
    lo, hi = float(min), float(max)
    if lo == 0.0 and hi == 0.0:
        lo = float(arr.min()) if arr.size else 0.0
        hi = float(arr.max()) if arr.size else 1.0
        if lo == hi:
            lo -= 0.5
            hi += 0.5
    counts, _ = _syn.histogram(arr, bins=bins, range=(lo, hi))
    return _from_np(counts.astype(_syn.float32), device=_tensor_device(tensor))


def searchsorted(
    sorted_sequence: Any,
    values: Any,
    out_int32: bool = False,
    right: bool = False,
    side: str | None = None,
):
    seq = _to_np(sorted_sequence)
    vals = _to_np(values)
    s_side = side if side is not None else ("right" if right else "left")
    if seq.ndim == 1:
        out = _syn.searchsorted(seq, vals, side=s_side)
    else:
        # Batched last-dim searchsorted
        lead_shape = vals.shape[:-1]
        seq_b = _syn.broadcast_to(seq, lead_shape + (seq.shape[-1],)).reshape(-1, seq.shape[-1])
        vals_b = vals.reshape(-1, vals.shape[-1])
        res = _syn.empty(vals_b.shape, dtype=_syn.int64)
        for i in range(seq_b.shape[0]):
            res[i] = _syn.searchsorted(seq_b[i], vals_b[i], side=s_side)
        out = res.reshape(vals.shape)
    dt = _syn.int32 if out_int32 else _syn.int64
    return _from_np(out.astype(dt, copy=False), device=_tensor_device(values))


def bucketize(tensor: Any, boundaries: Any, out_int32: bool = False, right: bool = False):
    return searchsorted(boundaries, tensor, out_int32=out_int32, right=right)


def isin(elements: Any, test_elements: Any, assume_unique: bool = False, invert: bool = False):
    el = _to_np(elements)
    te = _to_np(test_elements)
    out = _syn.isin(el, te, assume_unique=assume_unique, invert=invert)
    return _from_np(out.astype(_syn.bool_), device=_tensor_device(elements))


def cdist(x1: Any, x2: Any, p: float = 2.0):
    a = _to_np(x1, dtype=_syn.float32)
    b = _to_np(x2, dtype=_syn.float32)
    diff = a[..., :, None, :] - b[..., None, :, :]
    if p == 2.0:
        out = _syn.sqrt(_syn.maximum(_syn.sum(diff * diff, axis=-1), 0.0))
    elif p == 1.0:
        out = _syn.sum(_syn.abs(diff), axis=-1)
    elif _syn.isinf(p):
        out = _syn.max(_syn.abs(diff), axis=-1)
    elif p == 0.0:
        out = _syn.sum(diff != 0.0, axis=-1).astype(_syn.float32)
    else:
        out = _syn.power(_syn.sum(_syn.power(_syn.abs(diff), p), axis=-1), 1.0 / p)
    return _wrap_like(out.astype(_syn.float32, copy=False), x1)


def pdist(tensor: Any, p: float = 2.0):
    a = _to_np(tensor, dtype=_syn.float32)
    n = a.shape[0]
    iu, ju = _syn.triu_indices(n, k=1)
    diff = a[iu] - a[ju]
    if p == 2.0:
        out = _syn.sqrt(_syn.maximum(_syn.sum(diff * diff, axis=-1), 0.0))
    elif p == 1.0:
        out = _syn.sum(_syn.abs(diff), axis=-1)
    elif _syn.isinf(p):
        out = _syn.max(_syn.abs(diff), axis=-1)
    else:
        out = _syn.power(_syn.sum(_syn.power(_syn.abs(diff), p), axis=-1), 1.0 / p)
    return _wrap_like(out.astype(_syn.float32, copy=False), tensor)


__all__ = [
    "index_put",
    "index_add",
    "masked_scatter",
    "take_along_dim",
    "bincount",
    "histc",
    "bucketize",
    "searchsorted",
    "isin",
    "cdist",
    "pdist",
]
