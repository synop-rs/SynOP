"""PyTorch-compatible `synop.special` special mathematical functions."""

from __future__ import annotations

import math
from typing import Any, Optional
import numpy as np

from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np
from synop.ops.math_special import bessel, digamma, erf, erfc, lgamma

gammaln = lgamma


def bessel_j0(x: Any):
    return bessel(x, kind="j0")


def bessel_j1(x: Any):
    return bessel(x, kind="j1")


def i0(x: Any):
    return bessel(x, kind="i0")


def expit(x: Any):
    a = _to_np(x, dtype=np.float64)
    return _from_np((1.0 / (1.0 + np.exp(-np.clip(a, -60.0, 60.0)))).astype(np.float32), device=_tensor_device(x))


def logit(x: Any, eps: Optional[float] = None):
    a = _to_np(x, dtype=np.float64)
    if eps is not None:
        a = np.clip(a, float(eps), 1.0 - float(eps))
    return _from_np(np.log(a / (1.0 - a)).astype(np.float32), device=_tensor_device(x))


def logsumexp(x: Any, dim: int = -1, keepdim: bool = False):
    a = _to_np(x, dtype=np.float64)
    d = _normalize_dim(dim, a.ndim)
    m = np.max(a, axis=d, keepdims=True)
    res = m + np.log(np.sum(np.exp(a - m), axis=d, keepdims=True))
    if not keepdim:
        res = np.squeeze(res, axis=d)
    return _from_np(res.astype(np.float32), device=_tensor_device(x))


def entr(x: Any):
    a = _to_np(x, dtype=np.float64)
    out = np.where(a > 0, -a * np.log(np.where(a > 0, a, 1.0)), np.where(a == 0, 0.0, -np.inf))
    return _from_np(out.astype(np.float32), device=_tensor_device(x))


def ndtr(x: Any):
    a = _to_np(x, dtype=np.float64)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    vec_erf = np.vectorize(math.erf, otypes=[np.float64])
    return _from_np((0.5 * (1.0 + vec_erf(a * inv_sqrt2))).astype(np.float32), device=_tensor_device(x))


__all__ = [
    "erf",
    "erfc",
    "lgamma",
    "gammaln",
    "digamma",
    "i0",
    "bessel_j0",
    "bessel_j1",
    "expit",
    "logit",
    "logsumexp",
    "entr",
    "ndtr",
]
