"""Shared zero-duplication conversion & device-preservation helpers for SynOP long-tail ops."""

from __future__ import annotations

import contextlib
import threading
from typing import Any, Iterator, Optional, Tuple
import numpy as np

from synop import _core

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
    """Verifies a CPU or accelerator `synop.Tensor` contains zero NaN/Inf values via Rust scan."""
    if _is_synop_tensor(tensor):
        arr = _to_np(tensor)
    else:
        arr = np.asarray(tensor)
    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
        bad = int(np.size(arr) - np.count_nonzero(np.isfinite(arr)))
        if bad > 0:
            nan_c = int(np.count_nonzero(np.isnan(arr)))
            inf_c = int(np.count_nonzero(np.isinf(arr)))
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


def _to_np(x: Any, dtype: Optional[np.dtype] = None) -> np.ndarray:
    """Extracts a contiguous NumPy array from a `synop.Tensor`, NumPy array, or Python sequence."""
    if _is_synop_tensor(x):
        dev = _tensor_device(x)
        t_cpu = x.cpu() if dev.startswith("cuda") else x
        try:
            arr = np.array(np.from_dlpack(t_cpu), copy=False)
        except Exception:
            if hasattr(t_cpu, "numpy"):
                arr = np.asarray(t_cpu.numpy())
            else:
                arr = np.asarray(t_cpu.to_list())
    else:
        arr = np.asarray(x)
    if dtype is not None and arr.dtype != dtype:
        arr = arr.astype(dtype, copy=False)
    return np.ascontiguousarray(arr)


def _from_np(arr: np.ndarray, device: str = "cpu", dtype: Optional[Any] = None) -> _core.Tensor:
    """Wraps a NumPy array into a `synop.Tensor` on `device` (preserving CUDA placement)."""
    a = np.ascontiguousarray(arr)
    if is_strict_finite() and (np.issubdtype(a.dtype, np.floating) or np.issubdtype(a.dtype, np.complexfloating)):
        if not np.all(np.isfinite(a)):
            nan_c = int(np.count_nonzero(np.isnan(a)))
            inf_c = int(np.count_nonzero(np.isinf(a)))
            raise FloatingPointError(
                f"SynOP strict_finite violation: produced non-finite tensor (nan={nan_c}, inf={inf_c}, shape={list(a.shape)})"
            )
    if not a.flags.writeable:
        a = a.copy()
    if a.ndim == 0:
        a = a.reshape(1)
    # Normalize unsupported numpy dtypes (e.g., complex128/float16 edge cases) cleanly
    if a.dtype == np.bool_:
        t = _core.from_dlpack(a)
    elif a.dtype in (
        np.float32,
        np.float64,
        np.float16,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.complex64,
        np.complex128,
    ):
        t = _core.from_dlpack(a)
    else:
        t = _core.from_dlpack(a.astype(np.float32))
    if device.startswith("cuda"):
        t = t.to(device)
    if dtype is not None and hasattr(t, "cast"):
        try:
            t = t.cast(dtype)
        except Exception:
            pass
    return t


def _wrap_like(arr: np.ndarray, ref: Any) -> _core.Tensor:
    return _from_np(arr, device=_tensor_device(ref))


def _normalize_dim(dim: int, ndim: int) -> int:
    d = dim + ndim if dim < 0 else dim
    if d < 0 or d >= ndim:
        raise IndexError(f"Dimension out of range (got {dim} for ndim={ndim})")
    return d
