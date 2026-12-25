"""Shared zero-duplication conversion & device-preservation helpers for SynOP long-tail ops."""

from __future__ import annotations

from typing import Any, Optional, Tuple
import numpy as np

from synop import _core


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
