"""Automatic Mixed Precision (`synop.autocast`) — PyTorch-compatible thread-local AMP policy."""

from __future__ import annotations

import functools
import threading
from typing import Any, Callable, Optional

_STATE = threading.local()

_VALID_AUTOCAST_DTYPES = {
    "bf16": "bf16",
    "bfloat16": "bf16",
    "f16": "f16",
    "fp16": "f16",
    "float16": "f16",
}


def _stack() -> list[Optional[str]]:
    st = getattr(_STATE, "stack", None)
    if st is None:
        st = []
        _STATE.stack = st
    return st


def get_autocast_dtype() -> Optional[str]:
    """Returns active autocast dtype (`'bf16'` or `'f16'`), or `None` if disabled."""
    st = getattr(_STATE, "stack", None)
    return st[-1] if st else None


def is_autocast_enabled() -> bool:
    """Returns `True` if inside an active `synop.autocast(...)` region."""
    return get_autocast_dtype() is not None


class autocast:
    """Context manager / decorator for Automatic Mixed Precision (BF16 / F16).

    Inside an active `autocast` region:
    - Tensor Core compute ops (`matmul`, `matmul_epilogue`, `sdpa`) automatically cast
      FP32 GPU inputs to the target low-precision dtype (`bf16` or `f16`).
    - Reductions, normalizations, and losses (`softmax`, `layernorm`, `rmsnorm`, `cross_entropy`)
      remain in FP32 for numerical stability.

    Example::
        with synop.autocast("bf16"):
            out = synop.compute.matmul_epilogue(a, b, bias=bias, epilogue="gelu")
    """

    def __init__(self, dtype: str = "bf16", enabled: bool = True) -> None:
        if enabled:
            key = str(dtype).strip().lower()
            if key not in _VALID_AUTOCAST_DTYPES:
                raise ValueError(
                    f"unsupported autocast dtype '{dtype}' (expected 'bf16' or 'f16')"
                )
            self._target: Optional[str] = _VALID_AUTOCAST_DTYPES[key]
        else:
            self._target = None

    def __enter__(self) -> "autocast":
        _stack().append(self._target)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        st = _stack()
        if st:
            st.pop()

    def __call__(self, fn: Callable[..., Any]) -> Callable[..., Any]:
        @functools.wraps(fn)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            with self:
                return fn(*args, **kwargs)

        return wrapped


__all__ = ["autocast", "get_autocast_dtype", "is_autocast_enabled"]
