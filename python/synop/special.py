"""PyTorch-compatible `synop.special` special mathematical functions."""

from __future__ import annotations

import math
from typing import Any, Optional

from synop import _nd as _syn
from synop._core import Tensor, compute as _compute, rl as _rl_core
from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, is_strict_finite, verify_finite
from synop.ops.math_special import bessel, digamma, erf, erfc, lgamma

gammaln = lgamma
symlog = _rl_core.symlog
symexp = _rl_core.symexp


def bessel_j0(x: Any):
    return bessel(x, kind="j0")


def bessel_j1(x: Any):
    return bessel(x, kind="j1")


def i0(x: Any):
    return bessel(x, kind="i0")


def _check_finite(t: Any, op: str) -> Any:
    if is_strict_finite():
        verify_finite(t, op)
    return t


def expit(x: Any):
    """Logistic sigmoid backed by Rust `_core.compute.activation(..., 'sigmoid')`."""
    t = x if isinstance(x, Tensor) else _from_np(_to_np(x, dtype=_syn.float32), device=_tensor_device(x))
    return _check_finite(_compute.activation(t, "sigmoid"), "special.expit")


def logit(x: Any, eps: Optional[float] = None):
    a = _to_np(x, dtype=_syn.float64)
    if eps is not None:
        a = _syn.clip(a, float(eps), 1.0 - float(eps))
    return _from_np(_syn.log(a / (1.0 - a)).astype(_syn.float32), device=_tensor_device(x))


def logsumexp(x: Any, dim: int = -1, keepdim: bool = False):
    """Stable log-sum-exp backed by Rust `_core.compute.logsumexp_dim`."""
    t = x if isinstance(x, Tensor) else _from_np(_to_np(x, dtype=_syn.float32), device=_tensor_device(x))
    d = _normalize_dim(dim, len(t.shape))
    return _check_finite(_compute.logsumexp_dim(t, int(d), bool(keepdim)), "special.logsumexp")


def entr(x: Any):
    a = _to_np(x, dtype=_syn.float64)
    out = _syn.where(a > 0, -a * _syn.log(_syn.where(a > 0, a, 1.0)), _syn.where(a == 0, 0.0, -_syn.inf))
    return _from_np(out.astype(_syn.float32), device=_tensor_device(x))


def ndtr(x: Any):
    """Standard normal CDF backed by Rust `synop_math::probability::erf_f64` via `erf`."""
    a = _to_np(x, dtype=_syn.float32)
    scaled = _from_np((a * (1.0 / math.sqrt(2.0))).astype(_syn.float32), device=_tensor_device(x))
    e = _to_np(erf(scaled), dtype=_syn.float32)
    return _check_finite(_from_np((0.5 * (1.0 + e)).astype(_syn.float32), device=_tensor_device(x)), "special.ndtr")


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
    "symlog",
    "symexp",
]
