"""Shared zero-NumPy conversion, finite-guard & device-preservation helpers for SynOP ops."""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator, Optional

from synop import _core
from synop import _nd as _syn

_STRICT_FINITE_TLS = threading.local()
_STRICT_FINITE_GLOBAL = False


def set_strict_finite(enabled: bool) -> None:
    """Enables/disables global NaN/Inf output guarding across all SynOP ops & layers."""
    global _STRICT_FINITE_GLOBAL
    _STRICT_FINITE_GLOBAL = bool(enabled)


def is_strict_finite() -> bool:
    return bool(getattr(_STRICT_FINITE_TLS, "enabled", False) or _STRICT_FINITE_GLOBAL)


@contextlib.contextmanager
def strict_finite(enabled: bool = True) -> Iterator[None]:
    """Scoped context manager rejecting any NaN/Inf produced by SynOP ops, losses, or layers."""
    prev = getattr(_STRICT_FINITE_TLS, "enabled", False)
    _STRICT_FINITE_TLS.enabled = bool(enabled)
    try:
        yield
    finally:
        _STRICT_FINITE_TLS.enabled = prev


def verify_finite(tensor: Any, name: str = "tensor") -> Any:
    """Verifies a CPU or accelerator `synop.Tensor` contains zero NaN/Inf values via native Rust scan."""
    if isinstance(tensor, _core.Tensor):
        dt = str(tensor.dtype).lower()
        if any(k in dt for k in ("f16", "f32", "f64", "bf16", "float", "fp8", "complex")):
            try:
                _core.compute.assert_finite(tensor, name)
                return tensor
            except RuntimeError as exc:
                raise FloatingPointError(str(exc)) from exc
            except Exception:
                pass
    arr = _to_np(tensor)
    if _syn.issubdtype(arr.dtype, _syn.floating) or _syn.issubdtype(arr.dtype, _syn.complexfloating):
        bad = int(arr.size - int(_syn.count_nonzero(_syn.isfinite(arr))))
        if bad > 0:
            nan_c = int(_syn.count_nonzero(_syn.isnan(arr)))
            inf_c = int(_syn.count_nonzero(_syn.isinf(arr)))
            raise FloatingPointError(
                f"SynOP non-finite guard violation on '{name}': {bad} non-finite elements "
                f"(nan={nan_c}, inf={inf_c}, shape={list(arr.shape)})"
            )
    return tensor


def _is_synop_tensor(x: Any) -> bool:
    return isinstance(x, _core.Tensor)


def _tensor_device(x: Any) -> str:
    if _is_synop_tensor(x):
        dev = getattr(x, "device", "cpu")
        return str(dev)
    return "cpu"


def _to_np(x: Any, dtype: Optional[Any] = None) -> _syn.SynArray:
    """Extracts a SynOP native `SynArray` from a `synop.Tensor`, external array, or Python sequence (zero NumPy)."""
    arr = _syn.asarray(x)
    if dtype is not None:
        target = _syn.dtype(dtype)
        if arr.dtype != target:
            arr = arr.astype(target, copy=False)
    return arr


def _from_np(arr: Any, device: str = "cpu", dtype: Optional[Any] = None) -> _core.Tensor:
    """Wraps a SynOP `SynArray` (or sequence) into a native Rust `synop.Tensor` on `device` (zero NumPy)."""
    a = _syn.asarray(arr)
    if is_strict_finite() and (_syn.issubdtype(a.dtype, _syn.floating) or _syn.issubdtype(a.dtype, _syn.complexfloating)):
        if not bool(_syn.all(_syn.isfinite(a))):
            nan_c = int(_syn.count_nonzero(_syn.isnan(a)))
            inf_c = int(_syn.count_nonzero(_syn.isinf(a)))
            raise FloatingPointError(
                f"SynOP strict_finite violation: produced non-finite tensor (nan={nan_c}, inf={inf_c}, shape={list(a.shape)})"
            )
    return a.to_synop_tensor(device=device, out_dtype=dtype)


def _wrap_like(arr: Any, ref: Any) -> _core.Tensor:
    return _from_np(arr, device=_tensor_device(ref))


def _normalize_dim(dim: int, ndim: int) -> int:
    d = dim + ndim if dim < 0 else dim
    if d < 0 or d >= ndim:
        raise IndexError(f"Dimension out of range (got {dim} for ndim={ndim})")
    return d
