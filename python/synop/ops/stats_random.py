"""Cumulative, order-statistic, integration, and probability sampling long-tail operators."""

from __future__ import annotations

from typing import Any, Sequence, Tuple
import numpy as np

from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like


def cumprod(x: Any, dim: int = 0):
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    return _wrap_like(np.cumprod(arr, axis=d), x)


def cummax(x: Any, dim: int = 0) -> Tuple[Any, Any]:
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    a = np.moveaxis(arr, d, 0)
    vals = np.empty_like(a)
    idxs = np.empty(a.shape, dtype=np.int64)
    vals[0] = a[0]
    idxs[0] = 0
    for i in range(1, a.shape[0]):
        better = a[i] >= vals[i - 1]
        vals[i] = np.where(better, a[i], vals[i - 1])
        idxs[i] = np.where(better, i, idxs[i - 1])
    dev = _tensor_device(x)
    return _from_np(np.moveaxis(vals, 0, d), dev), _from_np(np.moveaxis(idxs, 0, d), dev)


def cummin(x: Any, dim: int = 0) -> Tuple[Any, Any]:
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    a = np.moveaxis(arr, d, 0)
    vals = np.empty_like(a)
    idxs = np.empty(a.shape, dtype=np.int64)
    vals[0] = a[0]
    idxs[0] = 0
    for i in range(1, a.shape[0]):
        better = a[i] <= vals[i - 1]
        vals[i] = np.where(better, a[i], vals[i - 1])
        idxs[i] = np.where(better, i, idxs[i - 1])
    dev = _tensor_device(x)
    return _from_np(np.moveaxis(vals, 0, d), dev), _from_np(np.moveaxis(idxs, 0, d), dev)


def trapz(y: Any, x: Any | None = None, dx: float = 1.0, dim: int = -1):
    ay = _to_np(y, dtype=np.float32)
    d = _normalize_dim(dim, ay.ndim)
    ax = None if x is None else _to_np(x, dtype=np.float32)
    fn = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    out = fn(ay, x=ax, dx=dx, axis=d)
    return _wrap_like(np.asarray(out, dtype=ay.dtype), y)


def median(x: Any, dim: int | None = None, keepdim: bool = False):
    arr = _to_np(x)
    dev = _tensor_device(x)
    if dim is None:
        flat = np.sort(arr.reshape(-1))
        mid = (flat.size - 1) // 2  # PyTorch lower-median convention
        return _from_np(np.array([flat[mid]], dtype=arr.dtype), dev)
    d = _normalize_dim(dim, arr.ndim)
    order = np.argsort(arr, axis=d, kind="stable")
    mid = (arr.shape[d] - 1) // 2
    idx_slice = np.take(order, mid, axis=d)
    val_slice = np.take_along_axis(arr, np.expand_dims(idx_slice, axis=d), axis=d)
    if not keepdim:
        val_slice = np.squeeze(val_slice, axis=d)
    else:
        idx_slice = np.expand_dims(idx_slice, axis=d)
    return _from_np(val_slice, dev), _from_np(idx_slice.astype(np.int64), dev)


def kthvalue(x: Any, k: int, dim: int = -1, keepdim: bool = False) -> Tuple[Any, Any]:
    arr = _to_np(x)
    d = _normalize_dim(dim, arr.ndim)
    order = np.argsort(arr, axis=d, kind="stable")
    idx_slice = np.take(order, int(k) - 1, axis=d)
    val_slice = np.take_along_axis(arr, np.expand_dims(idx_slice, axis=d), axis=d)
    if not keepdim:
        val_slice = np.squeeze(val_slice, axis=d)
    else:
        idx_slice = np.expand_dims(idx_slice, axis=d)
    dev = _tensor_device(x)
    return _from_np(val_slice, dev), _from_np(idx_slice.astype(np.int64), dev)


def multinomial(probs: Any, num_samples: int, replacement: bool = False):
    p = _to_np(probs, dtype=np.float64)
    rng = np.random.default_rng()
    if p.ndim == 1:
        pn = p / p.sum()
        out = rng.choice(p.shape[0], size=int(num_samples), replace=replacement, p=pn)
    else:
        out = np.empty((p.shape[0], int(num_samples)), dtype=np.int64)
        for i in range(p.shape[0]):
            pn = p[i] / p[i].sum()
            out[i] = rng.choice(p.shape[1], size=int(num_samples), replace=replacement, p=pn)
    return _from_np(out.astype(np.int64), device=_tensor_device(probs))


def poisson(rates: Any):
    r = _to_np(rates, dtype=np.float64)
    out = np.random.default_rng().poisson(np.maximum(r, 0.0)).astype(np.float32)
    return _wrap_like(out, rates)


def normal(mean: Any = 0.0, std: Any = 1.0, size: Sequence[int] | None = None, device: str = "cpu"):
    rng = np.random.default_rng()
    if size is not None:
        out = rng.normal(loc=float(mean), scale=float(std), size=tuple(int(s) for s in size)).astype(np.float32)
        return _from_np(out, device=device)
    m = _to_np(mean, dtype=np.float64)
    s = _to_np(std, dtype=np.float64)
    out = rng.normal(loc=m, scale=s).astype(np.float32)
    return _from_np(out, device=_tensor_device(mean) if not np.isscalar(mean) else _tensor_device(std))


def exponential(size: Sequence[int], lambd: float = 1.0, device: str = "cpu"):
    scale = 1.0 / float(lambd)
    out = np.random.default_rng().exponential(scale=scale, size=tuple(int(s) for s in size)).astype(np.float32)
    return _from_np(out, device=device)


def dirichlet(concentration: Any, sample_shape: Sequence[int] = ()):
    c = _to_np(concentration, dtype=np.float64)
    rng = np.random.default_rng()
    s_shape = tuple(int(s) for s in sample_shape)
    if c.ndim == 1:
        out = rng.dirichlet(c, size=s_shape if s_shape else None)
    else:
        flat = c.reshape(-1, c.shape[-1])
        draws = [rng.dirichlet(row, size=s_shape if s_shape else None) for row in flat]
        stacked = np.stack(draws, axis=-2 if s_shape else 0)
        out = stacked.reshape(s_shape + c.shape)
    return _from_np(out.astype(np.float32), device=_tensor_device(concentration))


def categorical(probs: Any | None = None, logits: Any | None = None, sample_shape: Sequence[int] = ()):
    if probs is None and logits is None:
        raise ValueError("categorical requires either `probs` or `logits`")
    if probs is not None:
        p = _to_np(probs, dtype=np.float64)
        ref = probs
    else:
        lg = _to_np(logits, dtype=np.float64)
        lg = lg - np.max(lg, axis=-1, keepdims=True)
        e = np.exp(lg)
        p = e / np.sum(e, axis=-1, keepdims=True)
        ref = logits
    p = p / np.sum(p, axis=-1, keepdims=True)
    cdf = np.cumsum(p, axis=-1)
    s_shape = tuple(int(s) for s in sample_shape)
    u = np.random.default_rng().random(size=s_shape + p.shape[:-1] + (1,))
    samples = np.sum(u > cdf, axis=-1).astype(np.int64)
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
