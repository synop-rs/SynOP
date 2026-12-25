"""Special math, fused ternary, bitwise, and IEEE-754 mantissa/exponent long-tail operators."""

from __future__ import annotations

import math
from typing import Any, Tuple
from synop.l3_tensor_math import _nd as _syn

from synop._core import Tensor, compute as _compute
from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np, _wrap_like, is_strict_finite, verify_finite

_vec_erf = _syn.vectorize(math.erf, otypes=[_syn.float64])
_vec_erfc = _syn.vectorize(math.erfc, otypes=[_syn.float64])
_vec_lgamma = _syn.vectorize(math.lgamma, otypes=[_syn.float64])


def _digamma_scalar(x: float) -> float:
    """Accurate digamma (psi) function via reflection + recurrence + asymptotic series."""
    if x <= 0.0 and x == math.floor(x):
        return float("nan")
    res = 0.0
    if x < 0.0:
        return _digamma_scalar(1.0 - x) - math.pi / math.tan(math.pi * x)
    while x < 7.0:
        res -= 1.0 / x
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    res += math.log(x) - 0.5 * inv - inv2 * (
        1.0 / 12.0 - inv2 * (1.0 / 120.0 - inv2 * (1.0 / 252.0 - inv2 / 240.0))
    )
    return res


_vec_digamma = _syn.vectorize(_digamma_scalar, otypes=[_syn.float64])


def _bessel_j0_scalar(x: float) -> float:
    """Bessel J0(x) via power series (|x| <= 8) and Hankel asymptotic expansion (|x| > 8)."""
    ax = abs(x)
    if ax <= 8.0:
        y = x * x
        term = 1.0
        s = 1.0
        for k in range(1, 25):
            term *= -y / (4.0 * k * k)
            s += term
            if abs(term) < 1e-16 * abs(s):
                break
        return s
    z = 8.0 / ax
    y = z * z
    xx = ax - 0.7853981633974483
    p0 = 1.0 + y * (-0.1098628627e-2 + y * (0.2734510407e-4 + y * (-0.2073370639e-5 + y * 0.2093887211e-6)))
    q0 = -0.1562499995e-1 + y * (0.1430488765e-3 + y * (-0.6911147651e-5 + y * (0.7621095161e-6 - y * 0.934945152e-7)))
    return math.sqrt(0.6366197723675814 / ax) * (math.cos(xx) * p0 - z * math.sin(xx) * q0)


def _bessel_j1_scalar(x: float) -> float:
    ax = abs(x)
    if ax <= 8.0:
        y = x * x
        term = 0.5 * x
        s = term
        for k in range(1, 25):
            term *= -y / (4.0 * k * (k + 1))
            s += term
            if abs(term) < 1e-16 * abs(s):
                break
        return s
    z = 8.0 / ax
    y = z * z
    xx = ax - 2.356194490192345
    p1 = 1.0 + y * (0.183105e-2 + y * (-0.3516396496e-4 + y * (0.2457520174e-5 + y * (-0.240337019e-6))))
    q1 = 0.04687499995 + y * (-0.2002690873e-3 + y * (0.8449199096e-5 + y * (-0.88228987e-6 + y * 0.105787412e-6)))
    ans = math.sqrt(0.6366197723675814 / ax) * (math.cos(xx) * p1 - z * math.sin(xx) * q1)
    return -ans if x < 0.0 else ans


def _bessel_i0_scalar(x: float) -> float:
    ax = abs(x)
    if ax < 3.75:
        t = (x / 3.75) ** 2
        return 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))
    t = 3.75 / ax
    return (math.exp(ax) / math.sqrt(ax)) * (
        0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))
    )


_vec_j0 = _syn.vectorize(_bessel_j0_scalar, otypes=[_syn.float64])
_vec_j1 = _syn.vectorize(_bessel_j1_scalar, otypes=[_syn.float64])
_vec_i0 = _syn.vectorize(_bessel_i0_scalar, otypes=[_syn.float64])


def erf(x: Any):
    if isinstance(x, Tensor) and x.is_floating_point() and x.element_size() == 4 and hasattr(_compute, "erf_tensor"):
        out = _compute.erf_tensor(x)
        return verify_finite(out, "erf") if is_strict_finite() else out
    a = _to_np(x)
    out = _vec_erf(a.astype(_syn.float64)).astype(a.dtype if _syn.issubdtype(a.dtype, _syn.floating) else _syn.float32)
    return _wrap_like(out, x)


def erfc(x: Any):
    if isinstance(x, Tensor) and x.is_floating_point() and x.element_size() == 4 and hasattr(_compute, "erfc_tensor"):
        out = _compute.erfc_tensor(x)
        return verify_finite(out, "erfc") if is_strict_finite() else out
    a = _to_np(x)
    out = _vec_erfc(a.astype(_syn.float64)).astype(a.dtype if _syn.issubdtype(a.dtype, _syn.floating) else _syn.float32)
    return _wrap_like(out, x)


def lgamma(x: Any):
    if isinstance(x, Tensor) and x.is_floating_point() and x.element_size() == 4 and hasattr(_compute, "lgamma_tensor"):
        out = _compute.lgamma_tensor(x)
        return verify_finite(out, "lgamma") if is_strict_finite() else out
    a = _to_np(x)
    out = _vec_lgamma(a.astype(_syn.float64)).astype(a.dtype if _syn.issubdtype(a.dtype, _syn.floating) else _syn.float32)
    return _wrap_like(out, x)


def digamma(x: Any):
    if isinstance(x, Tensor) and x.is_floating_point() and x.element_size() == 4 and hasattr(_compute, "digamma_tensor"):
        out = _compute.digamma_tensor(x)
        return verify_finite(out, "digamma") if is_strict_finite() else out
    a = _to_np(x)
    out = _vec_digamma(a.astype(_syn.float64)).astype(a.dtype if _syn.issubdtype(a.dtype, _syn.floating) else _syn.float32)
    return _wrap_like(out, x)


def bessel(x: Any, kind: str = "j0"):
    a = _to_np(x)
    fn = {"j0": _vec_j0, "j1": _vec_j1, "i0": _vec_i0}.get(kind.lower())
    if fn is None:
        raise ValueError(f"Unsupported Bessel kind {kind!r} (expected 'j0', 'j1', or 'i0')")
    out = fn(a.astype(_syn.float64)).astype(a.dtype if _syn.issubdtype(a.dtype, _syn.floating) else _syn.float32)
    return _wrap_like(out, x)


def atan2(y: Any, x: Any):
    ay, ax = _to_np(y), _to_np(x)
    dt = _syn.result_type(ay.dtype, ax.dtype)
    if not _syn.issubdtype(dt, _syn.floating):
        dt = _syn.float32
    return _wrap_like(_syn.arctan2(ay, ax).astype(dt, copy=False), y)


def lerp(start: Any, end: Any, weight: Any):
    s, e, w = _to_np(start), _to_np(end), _to_np(weight)
    out = s + w * (e - s)
    return _wrap_like(out.astype(s.dtype if _syn.issubdtype(s.dtype, _syn.floating) else _syn.float32, copy=False), start)


def addcmul(tensor: Any, tensor1: Any, tensor2: Any, value: float = 1.0):
    t, t1, t2 = _to_np(tensor), _to_np(tensor1), _to_np(tensor2)
    out = t + value * t1 * t2
    return _wrap_like(out.astype(t.dtype, copy=False), tensor)


def addcdiv(tensor: Any, tensor1: Any, tensor2: Any, value: float = 1.0):
    t, t1, t2 = _to_np(tensor), _to_np(tensor1), _to_np(tensor2)
    out = t + value * (t1 / t2)
    return _wrap_like(out.astype(t.dtype, copy=False), tensor)


def bitwise_and(a: Any, b: Any):
    return _wrap_like(_syn.bitwise_and(_to_np(a), _to_np(b)), a)


def bitwise_or(a: Any, b: Any):
    return _wrap_like(_syn.bitwise_or(_to_np(a), _to_np(b)), a)


def bitwise_xor(a: Any, b: Any):
    return _wrap_like(_syn.bitwise_xor(_to_np(a), _to_np(b)), a)


def bitwise_not(a: Any):
    return _wrap_like(_syn.bitwise_not(_to_np(a)), a)


def left_shift(a: Any, b: Any):
    return _wrap_like(_syn.left_shift(_to_np(a), _to_np(b)), a)


def right_shift(a: Any, b: Any):
    return _wrap_like(_syn.right_shift(_to_np(a), _to_np(b)), a)


def frexp(x: Any) -> Tuple[Any, Any]:
    a = _to_np(x)
    mant, exp = _syn.frexp(a)
    dev = _tensor_device(x)
    return _from_np(mant.astype(a.dtype, copy=False), device=dev), _from_np(exp.astype(_syn.int32), device=dev)


def ldexp(x: Any, other: Any):
    a = _to_np(x)
    e = _to_np(other, dtype=_syn.int32)
    out = _syn.ldexp(a, e)
    return _wrap_like(out.astype(a.dtype, copy=False), x)


__all__ = [
    "erf",
    "erfc",
    "lgamma",
    "digamma",
    "bessel",
    "atan2",
    "lerp",
    "addcmul",
    "addcdiv",
    "bitwise_and",
    "bitwise_or",
    "bitwise_xor",
    "bitwise_not",
    "left_shift",
    "right_shift",
    "frexp",
    "ldexp",
]
