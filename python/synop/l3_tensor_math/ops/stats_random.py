"""Cumulative, order-statistic, integration, and probability sampling long-tail operators."""

from __future__ import annotations

from typing import Any, Sequence, Tuple
from synop.l3_tensor_math import _nd as _syn

from synop.l3_tensor_math.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like


def cumprod(x: Any, dim: int = 0):
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    return _wrap_like(_syn.cumprod(arr, axis=d), x)


def cummax(x: Any, dim: int = 0) -> Tuple[Any, Any]:
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    a = _syn.moveaxis(arr, d, 0)
    vals = _syn.empty_like(a)
    idxs = _syn.empty(a.shape, dtype=_syn.int64)
    vals[0] = a[0]
    idxs[0] = 0
    for i in range(1, a.shape[0]):
        better = a[i] >= vals[i - 1]
        vals[i] = _syn.where(better, a[i], vals[i - 1])
        idxs[i] = _syn.where(better, i, idxs[i - 1])
    dev = _tensor_device(x)
    return _from_np(_syn.moveaxis(vals, 0, d), dev), _from_np(_syn.moveaxis(idxs, 0, d), dev)


def cummin(x: Any, dim: int = 0) -> Tuple[Any, Any]:
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    a = _syn.moveaxis(arr, d, 0)
    vals = _syn.empty_like(a)
    idxs = _syn.empty(a.shape, dtype=_syn.int64)
    vals[0] = a[0]
    idxs[0] = 0
    for i in range(1, a.shape[0]):
        better = a[i] <= vals[i - 1]
        vals[i] = _syn.where(better, a[i], vals[i - 1])
        idxs[i] = _syn.where(better, i, idxs[i - 1])
    dev = _tensor_device(x)
    return _from_np(_syn.moveaxis(vals, 0, d), dev), _from_np(_syn.moveaxis(idxs, 0, d), dev)


def trapz(y: Any, x: Any | None = None, dx: float = 1.0, dim: int = -1):
    ay = _to_np(y, dtype=_syn.float64)
    d = _normalize_dim(dim, ay.ndim)
    s1 = [slice(None)] * ay.ndim
    s2 = [slice(None)] * ay.ndim
    s1[d] = slice(1, None)
    s2[d] = slice(None, -1)
    avg = 0.5 * (ay[tuple(s1)] + ay[tuple(s2)])
    if x is None:
        out = _syn.sum(avg * float(dx), axis=d)
    else:
        ax = _to_np(x, dtype=_syn.float64)
        if ax.ndim == 1:
            dx_arr = _syn.diff(ax)
            sh = [1] * ay.ndim
            sh[d] = dx_arr.size
            dx_arr = dx_arr.reshape(*sh)
        else:
            dx_arr = _syn.diff(ax, axis=d)
        out = _syn.sum(avg * dx_arr, axis=d)
    return _wrap_like(_syn.asarray(out, dtype=_syn.float32), y)


def median(x: Any, dim: int | None = None, keepdim: bool = False):
    arr = _to_np(x)
    dev = _tensor_device(x)
    if dim is None:
        flat = _syn.sort(arr.reshape(-1))
        mid = (flat.size - 1) // 2  # PyTorch lower-median convention
        return _from_np(_syn.array([flat[mid]], dtype=arr.dtype), dev)
    d = _normalize_dim(dim, arr.ndim)
    order = _syn.argsort(arr, axis=d, kind="stable")
    mid = (arr.shape[d] - 1) // 2
    idx_slice = _syn.take(order, mid, axis=d)
    val_slice = _syn.take_along_axis(arr, _syn.expand_dims(idx_slice, axis=d), axis=d)
    if not keepdim:
        val_slice = _syn.squeeze(val_slice, axis=d)
    else:
        idx_slice = _syn.expand_dims(idx_slice, axis=d)
    return _from_np(val_slice, dev), _from_np(idx_slice.astype(_syn.int64), dev)


def kthvalue(x: Any, k: int, dim: int = -1, keepdim: bool = False) -> Tuple[Any, Any]:
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    order = _syn.argsort(arr, axis=d, kind="stable")
    idx_slice = _syn.take(order, int(k) - 1, axis=d)
    val_slice = _syn.take_along_axis(arr, _syn.expand_dims(idx_slice, axis=d), axis=d)
    if not keepdim:
        val_slice = _syn.squeeze(val_slice, axis=d)
    else:
        idx_slice = _syn.expand_dims(idx_slice, axis=d)
    dev = _tensor_device(x)
    return _from_np(val_slice, dev), _from_np(idx_slice.astype(_syn.int64), dev)


def multinomial(probs: Any, num_samples: int, replacement: bool = False):
    p = _to_np(probs, dtype=_syn.float64)
    rng = _syn.random.default_rng()
    if p.ndim == 1:
        pn = p / p.sum()
        out = rng.choice(p.shape[0], size=int(num_samples), replace=replacement, p=pn)
    else:
        out = _syn.empty((p.shape[0], int(num_samples)), dtype=_syn.int64)
        for i in range(p.shape[0]):
            pn = p[i] / p[i].sum()
            out[i] = rng.choice(p.shape[1], size=int(num_samples), replace=replacement, p=pn)
    return _from_np(out.astype(_syn.int64), device=_tensor_device(probs))


def poisson(rates: Any):
    r = _to_np(rates, dtype=_syn.float64)
    out = _syn.random.default_rng().poisson(_syn.maximum(r, 0.0)).astype(_syn.float32)
    return _wrap_like(out, rates)


def normal(mean: Any = 0.0, std: Any = 1.0, size: Sequence[int] | None = None, device: str = "cpu"):
    rng = _syn.random.default_rng()
    if size is not None:
        out = rng.normal(loc=float(mean), scale=float(std), size=tuple(int(s) for s in size)).astype(_syn.float32)
        return _from_np(out, device=device)
    m = _to_np(mean, dtype=_syn.float64)
    s = _to_np(std, dtype=_syn.float64)
    out = rng.normal(loc=m, scale=s).astype(_syn.float32)
    return _from_np(out, device=_tensor_device(mean) if not _syn.isscalar(mean) else _tensor_device(std))


def exponential(size: Sequence[int], lambd: float = 1.0, device: str = "cpu"):
    scale = 1.0 / float(lambd)
    out = _syn.random.default_rng().exponential(scale=scale, size=tuple(int(s) for s in size)).astype(_syn.float32)
    return _from_np(out, device=device)


def dirichlet(concentration: Any, sample_shape: Sequence[int] = ()):
    c = _to_np(concentration, dtype=_syn.float64)
    rng = _syn.random.default_rng()
    s_shape = tuple(int(s) for s in sample_shape)
    if c.ndim == 1:
        out = rng.dirichlet(c, size=s_shape if s_shape else None)
    else:
        flat = c.reshape(-1, c.shape[-1])
        draws = [rng.dirichlet(row, size=s_shape if s_shape else None) for row in flat]
        stacked = _syn.stack(draws, axis=-2 if s_shape else 0)
        out = stacked.reshape(s_shape + c.shape)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(concentration))


def categorical(probs: Any | None = None, logits: Any | None = None, sample_shape: Sequence[int] = ()):
    if probs is None and logits is None:
        raise ValueError("categorical requires either `probs` or `logits`")
    if probs is not None:
        p = _to_np(probs, dtype=_syn.float64)
        ref = probs
    else:
        lg = _to_np(logits, dtype=_syn.float64)
        lg = lg - _syn.max(lg, axis=-1, keepdims=True)
        e = _syn.exp(lg)
        p = e / _syn.sum(e, axis=-1, keepdims=True)
        ref = logits
    p = p / _syn.sum(p, axis=-1, keepdims=True)
    cdf = _syn.cumsum(p, axis=-1)
    s_shape = tuple(int(s) for s in sample_shape)
    u = _syn.random.default_rng().random(size=s_shape + p.shape[:-1] + (1,))
    samples = _syn.sum(u > cdf, axis=-1).astype(_syn.int64)
    return _from_np(samples, device=_tensor_device(ref))


__all__ = [
    "cumprod",
    "cummax",
    "cummin",
    "trapz",
    "median",
    "kthvalue",
    "multinomial",
    "poisson",
    "normal",
    "exponential",
    "dirichlet",
    "categorical",
]
