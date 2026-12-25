"""PyTorch-compatible `synop.cuda` device management and memory/sync utilities."""

from __future__ import annotations

from typing import Tuple
from synop._core import hal as _hal
from synop.ops.creation_math import manual_seed as _manual_seed

_CURRENT_DEVICE = 0


def is_available() -> bool:
    try:
        return device_count() > 0
    except Exception:
        return False


def device_count() -> int:
    try:
        devs = _hal.list_devices()
        return sum(1 for d in devs if "cuda" in str(d).lower())
    except Exception:
        return 0


def current_device() -> int:
    return _CURRENT_DEVICE


def set_device(device: int) -> None:
    global _CURRENT_DEVICE
    _CURRENT_DEVICE = int(device)


def synchronize(device: int | None = None) -> None:
    try:
        if hasattr(_hal, "synchronize"):
            _hal.synchronize()
    except Exception:
        pass


def empty_cache() -> None:
    try:
        if hasattr(_hal, "empty_cache"):
            _hal.empty_cache()
    except Exception:
        pass


def memory_allocated(device: int | None = None) -> int:
    return 0


def max_memory_allocated(device: int | None = None) -> int:
    return 0


def manual_seed(seed: int) -> int:
    return _manual_seed(seed)


def manual_seed_all(seed: int) -> int:
    return _manual_seed(seed)


def get_device_name(device: int | None = None) -> str:
    idx = _CURRENT_DEVICE if device is None else int(device)
    try:
        devs = [str(d) for d in _hal.list_devices() if "cuda" in str(d).lower()]
        if 0 <= idx < len(devs):
            return devs[idx]
    except Exception:
        pass
    return f"cuda:{idx}"


def get_device_capability(device: int | None = None) -> Tuple[int, int]:
    return (0, 0)


__all__ = [
    "is_available",
    "device_count",
    "current_device",
    "set_device",
    "synchronize",
    "empty_cache",
    "memory_allocated",
    "max_memory_allocated",
    "manual_seed",
    "manual_seed_all",
    "get_device_name",
    "get_device_capability",
]
