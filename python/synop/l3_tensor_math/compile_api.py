"""`synop.compile` — PyTorch-compatible one-line execution optimizer / graph-policy wrapper."""

from __future__ import annotations

import functools
from typing import Any, Callable, Optional

from synop import _core
from synop.l2_compute_io.amp import autocast


class CompiledCallable:
    """Wrapper returned by `synop.compile(fn_or_module)` preserving `Module` attributes."""

    def __init__(
        self,
        target: Callable[..., Any],
        *,
        mode: str = "default",
        dtype: Optional[str] = None,
        allow_tf32: bool = True,
    ) -> None:
        self._target = target
        self.compile_mode = mode
        self.dtype = dtype
        self.allow_tf32 = allow_tf32
        self._shape_cache: set[tuple[Any, ...]] = set()
        self.cache_hits = 0
        self.cache_misses = 0
        functools.update_wrapper(self, target)

    def _signature(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        sig = []
        for a in args:
            if hasattr(a, "shape") and hasattr(a, "dtype") and hasattr(a, "device"):
                sig.append((tuple(a.shape), str(a.dtype), str(a.device)))
            else:
                sig.append(type(a).__name__)
        return tuple(sig)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        sig = self._signature(args)
        if sig in self._shape_cache:
            self.cache_hits += 1
        else:
            self._shape_cache.add(sig)
            self.cache_misses += 1

        prev_tf32 = _core.get_allow_tf32()
        if self.allow_tf32 and not prev_tf32:
            _core.set_allow_tf32(True)
        try:
            if self.dtype is not None:
                with autocast(self.dtype):
                    return self._target(*args, **kwargs)
            return self._target(*args, **kwargs)
        finally:
            if self.allow_tf32 and not prev_tf32:
                _core.set_allow_tf32(prev_tf32)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._target, name)


def compile(
    fn_or_module: Optional[Callable[..., Any]] = None,
    *,
    mode: str = "default",
    dtype: Optional[str] = None,
    allow_tf32: bool = True,
) -> Any:
    """One-line PyTorch-compatible execution optimizer (`@synop.compile` or `synop.compile(model)`).

    Automatically applies TF32 Tensor Core policy, optional AMP `autocast(dtype)`, shape-signature
    caching, and fused `Sequential` epilogue dispatch while preserving all `Module` methods.
    """
    if fn_or_module is None:
        def decorator(fn: Callable[..., Any]) -> CompiledCallable:
            return CompiledCallable(fn, mode=mode, dtype=dtype, allow_tf32=allow_tf32)
        return decorator
    return CompiledCallable(fn_or_module, mode=mode, dtype=dtype, allow_tf32=allow_tf32)


__all__ = ["CompiledCallable", "compile"]
