"""Hardware-agnostic multi-backend accelerator API (`synop.accelerator`, PyTorch 2.6+ `torch.accelerator` parity).

Supports CUDA, ROCm, Metal, Vulkan, TPU, NPU, and CPU uniformly via `synop._core.hal`.
"""

from __future__ import annotations

from typing import List, Optional
from synop._core import hal as _hal

_CURRENT_INDEX = 0
_ACCELERATOR_KINDS = ("cuda", "rocm", "metal", "mps", "vulkan", "tpu", "npu")


def list_devices() -> List[str]:
    try:
        return [str(d) for d in _hal.list_devices()]
    except Exception:
        return ["cpu"]


def _accel_devices() -> List[str]:
    return [d for d in list_devices() if any(k in d.lower() for k in _ACCELERATOR_KINDS)]


def is_available() -> bool:
    return len(_accel_devices()) > 0


def device_count() -> int:
    return len(_accel_devices())


def current_accelerator(check_available: bool = False) -> Optional[str]:
    accels = _accel_devices()
    if accels:
        idx = min(_CURRENT_INDEX, len(accels) - 1)
        return accels[idx]
    return None if check_available else "cpu"


def current_device_index() -> int:
    return _CURRENT_INDEX


def set_device_index(device_index: int) -> None:
    global _CURRENT_INDEX
    _CURRENT_INDEX = int(device_index)


def synchronize(device: Optional[str] = None) -> None:
    try:
        if hasattr(_hal, "synchronize"):
            _hal.synchronize()
    except Exception:
        pass


def resolve_device(device: Optional[str] = "cpu") -> str:
    """Resolves `'auto'` or `None` to the active accelerator (or `'cpu'`)."""
    if not device or device == "auto":
        return current_accelerator() or "cpu"
    return str(device)


def empty_cache() -> None:
    try:
        if hasattr(_hal, "empty_cache"):
            _hal.empty_cache()
    except Exception:
        pass


__all__ = [
    "list_devices",
    "is_available",
    "device_count",
    "current_accelerator",
    "current_device_index",
    "set_device_index",
    "resolve_device",
    "synchronize",
    "empty_cache",
]
