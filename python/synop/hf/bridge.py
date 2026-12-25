"""Zero-copy DLPack PyTorch <-> SynOP bridge helpers and execution stats (`synop.hf.bridge`)."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple

from synop import _core
from synop._core import Tensor as SynopTensor


@dataclass
class ReinterpretationStats:
    """Honest runtime execution accounting for `SynopTorchDispatchMode`."""

    synop_ops: int = 0
    metadata_ops: int = 0
    synop_op_counts: Dict[str, int] = field(default_factory=dict)
    unmapped_compute_ops: Dict[str, int] = field(default_factory=dict)

    def record_synop(self, op_name: str) -> None:
        self.synop_ops += 1
        self.synop_op_counts[op_name] = self.synop_op_counts.get(op_name, 0) + 1

    def record_metadata(self) -> None:
        self.metadata_ops += 1

    def record_unmapped(self, op_name: str) -> None:
        self.unmapped_compute_ops[op_name] = self.unmapped_compute_ops.get(op_name, 0) + 1

    def reset(self) -> None:
        self.synop_ops = 0
        self.metadata_ops = 0
        self.synop_op_counts.clear()
        self.unmapped_compute_ops.clear()

    @property
    def total_compute_ops(self) -> int:
        return self.synop_ops + sum(self.unmapped_compute_ops.values())

    @property
    def synop_compute_coverage(self) -> float:
        tot = self.total_compute_ops
        return 1.0 if tot == 0 else self.synop_ops / tot


def _is_floating_pt(t: Any, torch: Any) -> bool:
    return isinstance(t, torch.Tensor) and t.is_floating_point()


def _pt_dtype_str(dt: Any, torch: Any) -> str:
    if dt == torch.float32:
        return "float32"
    if dt == torch.bfloat16:
        return "bf16"
    if dt == torch.float16:
        return "float16"
    if dt == torch.float64:
        return "float64"
    if dt == torch.int64:
        return "int64"
    if dt == torch.int32:
        return "int32"
    if dt == torch.uint8:
        return "uint8"
    if dt == torch.bool:
        return "bool"
    return "float32"


def _pt_to_synop(t: Any, torch: Any) -> Tuple[SynopTensor, Tuple[int, ...], Any]:
    """Converts a PyTorch Tensor into a SynOP Tensor via zero-copy DLPack (CPU or CUDA).

    Returns `(synop_tensor, orig_shape, orig_pt_dtype)`. 0-D scalars are promoted to `[1]`
    for SynOP compute and restored by `_synop_to_pt`.
    """
    orig_shape = tuple(int(s) for s in t.shape)
    orig_dtype = t.dtype
    src = t.detach()
    if src.ndim == 0:
        src = src.reshape(1)
    if not src.is_contiguous():
        src = src.contiguous()
    if src.is_cuda:
        torch.cuda.current_stream(src.device).synchronize()
    s = _core.from_dlpack(src)
    return s, orig_shape, orig_dtype


def _synop_to_pt(
    s: SynopTensor,
    torch: Any,
    *,
    target_shape: Optional[Tuple[int, ...]] = None,
    target_dtype: Any = None,
) -> Any:
    """Converts a SynOP Tensor back into a PyTorch Tensor via zero-copy DLPack."""
    out = torch.from_dlpack(s)
    if target_dtype is not None and out.dtype != target_dtype:
        out = out.to(dtype=target_dtype)
    if target_shape is not None and tuple(int(x) for x in out.shape) != target_shape:
        out = out.reshape(target_shape)
    return out


def _as_f32_if_needed(s: SynopTensor, allow_half: bool = True) -> Tuple[SynopTensor, Optional[str]]:
    """Casts non-F32 float tensors to F32 on the same device when a Rust op expects F32."""
    dt = str(s.dtype).lower()
    if dt in ("f32", "float32"):
        return s, None
    if allow_half and dt in ("bf16", "bfloat16", "f16", "float16"):
        return s, None
    return s.cast("float32"), dt


def _cast_back(s: SynopTensor, orig_dt: Optional[str]) -> SynopTensor:
    if orig_dt is None:
        return s
    if orig_dt in ("bf16", "bfloat16"):
        return s.cast("bf16")
    if orig_dt in ("f16", "float16"):
        return s.cast("float16")
    if orig_dt in ("f64", "float64"):
        return s.cast("float64")
    return s


def _synop_scalar_tensor(val: float, like: SynopTensor) -> SynopTensor:
    """Creates a 1-element SynOP tensor on the same device & dtype as `like`."""
    dev = str(like.device)
    t = SynopTensor.from_list([float(val)], [1], device=dev)
    dt = str(like.dtype).lower()
    if dt in ("bf16", "bfloat16"):
        return t.cast("bf16")
    if dt in ("f16", "float16"):
        return t.cast("float16")
    if dt in ("f64", "float64"):
        return t.cast("float64")
    return t


def _pair(v: Any) -> list[int]:
    if isinstance(v, (tuple, list)):
        return [int(v[0]), int(v[1])]
    iv = int(v)
    return [iv, iv]


def _triple(v: Any) -> list[int]:
    if isinstance(v, (tuple, list)):
        return [int(v[0]), int(v[1]), int(v[2])]
    iv = int(v)
    return [iv, iv, iv]


def _norm_dim(dim: int, rank: int) -> int:
    return dim + rank if dim < 0 else dim


def _arg(args: Tuple[Any, ...], kwargs: Dict[str, Any], idx: int, *names: str, default: Any = None) -> Any:
    """Safely extracts positional or keyword argument regardless of calling convention."""
    if len(args) > idx:
        return args[idx]
    for name in names:
        if name in kwargs:
            return kwargs[name]
    return default


def _any_requires_grad(objs: Sequence[Any], torch: Any) -> bool:
    for o in objs:
        if isinstance(o, torch.Tensor) and o.requires_grad:
            return True
    return False


__all__ = [
    "ReinterpretationStats",
    "_any_requires_grad",
    "_arg",
    "_as_f32_if_needed",
    "_cast_back",
    "_is_floating_pt",
    "_norm_dim",
    "_pair",
    "_pt_dtype_str",
    "_pt_to_synop",
    "_synop_scalar_tensor",
    "_synop_to_pt",
    "_triple",
]
