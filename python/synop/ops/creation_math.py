"""Top-level PyTorch-compatible tensor creation, random, math, stacking, checkpointing, and grad-mode APIs (66 ops)."""

from __future__ import annotations

import contextlib
import math
import pickle
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence, Tuple, Union
from synop import _nd as _syn

from synop._core import Tensor, compute as _compute
from synop.engine import no_grad
from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like

_GLOBAL_RNG = _syn.random.default_rng()


def _parse_shape(size: Any) -> Tuple[int, ...]:
    if len(size) == 1 and isinstance(size[0], (tuple, list)):
        return tuple(int(s) for s in size[0])
    return tuple(int(s) for s in size)


def _np_dtype(dtype: Any) -> _syn.dtype:
    if dtype is None:
        return _syn.float32
    if isinstance(dtype, _syn.dtype) or (isinstance(dtype, type) and issubclass(dtype, _syn.generic)):
        return _syn.dtype(dtype)
    s = str(dtype).lower()
    mapping = {
        "f32": _syn.float32, "float32": _syn.float32, "float": _syn.float32,
        "f64": _syn.float64, "float64": _syn.float64, "double": _syn.float64,
        "f16": _syn.float16, "float16": _syn.float16, "half": _syn.float16,
        "i64": _syn.int64, "int64": _syn.int64, "long": _syn.int64,
        "i32": _syn.int32, "int32": _syn.int32, "int": _syn.int32,
        "i16": _syn.int16, "int16": _syn.int16, "short": _syn.int16,
        "i8": _syn.int8, "int8": _syn.int8,
        "u8": _syn.uint8, "uint8": _syn.uint8, "byte": _syn.uint8,
        "bool": _syn.bool_,
        "c64": _syn.complex64, "complex64": _syn.complex64,
        "c128": _syn.complex128, "complex128": _syn.complex128,
    }
    return _syn.dtype(mapping.get(s, _syn.float32))


def _make_tensor(arr: _syn.ndarray, dtype: Any = None, device: Any = "cpu") -> Tensor:
    dev = str(device) if device is not None else "cpu"
    dt = _np_dtype(dtype) if dtype is not None else arr.dtype
    return _from_np(arr.astype(dt, copy=False), device=dev)


# ---------------------------------------------------------------------------
# 1. Creation & Random (20)
# ---------------------------------------------------------------------------


def is_tensor(obj: Any) -> bool:
    return isinstance(obj, Tensor)


def from_numpy(ndarray: Any) -> Tensor:
    return _from_np(_syn.asarray(ndarray), device="cpu")


def as_tensor(data: Any, dtype: Any = None, device: Any = None) -> Tensor:
    if isinstance(data, Tensor) and dtype is None and device is None:
        return data
    arr = _to_np(data)
    dev = str(device) if device is not None else _tensor_device(data)
    return _make_tensor(arr, dtype=dtype, device=dev)


def zeros(*size: Any, dtype: Any = None, device: Any = "cpu") -> Tensor:
    shape = list(_parse_shape(size))
    if dtype is None and shape:
        return Tensor.zeros(shape, device=str(device))
    return _make_tensor(_syn.zeros(tuple(shape), dtype=_np_dtype(dtype)), device=device)


def zeros_like(input: Any, dtype: Any = None, device: Any = None) -> Tensor:
    if isinstance(input, Tensor) and dtype is None and input.is_floating_point() and input.element_size() == 4:
        dev = str(device) if device is not None else _tensor_device(input)
        return Tensor.zeros(list(input.shape), device=dev)
    arr = _to_np(input)
    dev = str(device) if device is not None else _tensor_device(input)
    dt = _np_dtype(dtype) if dtype is not None else arr.dtype
    return _from_np(_syn.zeros_like(arr, dtype=dt), device=dev)


def ones(*size: Any, dtype: Any = None, device: Any = "cpu") -> Tensor:
    shape = list(_parse_shape(size))
    if dtype is None and shape:
        return Tensor.ones(shape, device=str(device))
    return _make_tensor(_syn.ones(tuple(shape), dtype=_np_dtype(dtype)), device=device)


def ones_like(input: Any, dtype: Any = None, device: Any = None) -> Tensor:
    if isinstance(input, Tensor) and dtype is None and input.is_floating_point() and input.element_size() == 4:
        dev = str(device) if device is not None else _tensor_device(input)
        return Tensor.ones(list(input.shape), device=dev)
    arr = _to_np(input)
    dev = str(device) if device is not None else _tensor_device(input)
    dt = _np_dtype(dtype) if dtype is not None else arr.dtype
    return _from_np(_syn.ones_like(arr, dtype=dt), device=dev)


def full(size: Sequence[int], fill_value: Any, dtype: Any = None, device: Any = "cpu") -> Tensor:
    shape = [int(size)] if isinstance(size, int) else [int(s) for s in size]
    if dtype is None and isinstance(fill_value, float) and shape:
        t = Tensor.zeros(shape, device=str(device))
        t.fill_(float(fill_value))
        return t
    dt = _np_dtype(dtype) if dtype is not None else (_syn.float32 if isinstance(fill_value, float) else _syn.int64 if isinstance(fill_value, int) else _syn.float32)
    return _from_np(_syn.full(tuple(shape), fill_value, dtype=dt), device=str(device))


def full_like(input: Any, fill_value: Any, dtype: Any = None, device: Any = None) -> Tensor:
    if isinstance(input, Tensor) and dtype is None and input.is_floating_point() and input.element_size() == 4:
        dev = str(device) if device is not None else _tensor_device(input)
        t = Tensor.zeros(list(input.shape), device=dev)
        t.fill_(float(fill_value))
        return t
    arr = _to_np(input)
    dev = str(device) if device is not None else _tensor_device(input)
    dt = _np_dtype(dtype) if dtype is not None else arr.dtype
    return _from_np(_syn.full_like(arr, fill_value, dtype=dt), device=dev)


def empty(*size: Any, dtype: Any = None, device: Any = "cpu") -> Tensor:
    return _make_tensor(_syn.empty(_parse_shape(size), dtype=_np_dtype(dtype)), device=device)


def empty_like(input: Any, dtype: Any = None, device: Any = None) -> Tensor:
    arr = _to_np(input)
    dev = str(device) if device is not None else _tensor_device(input)
    dt = _np_dtype(dtype) if dtype is not None else arr.dtype
    return _from_np(_syn.empty_like(arr, dtype=dt), device=dev)


def arange(start: Any, end: Any = None, step: Any = 1, dtype: Any = None, device: Any = "cpu") -> Tensor:
    if end is None:
        arr = _syn.arange(0, start, step)
    else:
        arr = _syn.arange(start, end, step)
    dt = _np_dtype(dtype) if dtype is not None else (_syn.int64 if _syn.issubdtype(arr.dtype, _syn.integer) else _syn.float32)
    return _from_np(arr.astype(dt, copy=False), device=str(device))


def linspace(start: float, end: float, steps: int, dtype: Any = None, device: Any = "cpu") -> Tensor:
    arr = _syn.linspace(float(start), float(end), int(steps), dtype=_np_dtype(dtype))
    return _from_np(arr, device=str(device))


def logspace(start: float, end: float, steps: int, base: float = 10.0, dtype: Any = None, device: Any = "cpu") -> Tensor:
    arr = _syn.logspace(float(start), float(end), int(steps), base=float(base), dtype=_np_dtype(dtype))
    return _from_np(arr, device=str(device))


def eye(n: int, m: Optional[int] = None, dtype: Any = None, device: Any = "cpu") -> Tensor:
    arr = _syn.eye(int(n), int(n if m is None else m), dtype=_np_dtype(dtype))
    return _from_np(arr, device=str(device))


def manual_seed(seed: int) -> int:
    global _GLOBAL_RNG
    s = int(seed)
    _GLOBAL_RNG = _syn.random.default_rng(s)
    _syn.random.seed(s & 0xFFFFFFFF)
    return s


def rand(*size: Any, dtype: Any = None, device: Any = "cpu") -> Tensor:
    arr = _GLOBAL_RNG.random(_parse_shape(size)).astype(_np_dtype(dtype))
    return _from_np(arr, device=str(device))


def randn(*size: Any, dtype: Any = None, device: Any = "cpu") -> Tensor:
    arr = _GLOBAL_RNG.standard_normal(_parse_shape(size)).astype(_np_dtype(dtype))
    return _from_np(arr, device=str(device))


def randint(low: int, high: Optional[int] = None, size: Sequence[int] = (1,), dtype: Any = None, device: Any = "cpu") -> Tensor:
    if high is None:
        lo, hi = 0, int(low)
    else:
        lo, hi = int(low), int(high)
    dt = _np_dtype(dtype) if dtype is not None else _syn.int64
    arr = _GLOBAL_RNG.integers(lo, hi, size=tuple(int(s) for s in size), dtype=dt)
    return _from_np(arr, device=str(device))


def randperm(n: int, dtype: Any = None, device: Any = "cpu") -> Tensor:
    dt = _np_dtype(dtype) if dtype is not None else _syn.int64
    arr = _GLOBAL_RNG.permutation(int(n)).astype(dt)
    return _from_np(arr, device=str(device))


# ---------------------------------------------------------------------------
# 2. Stacking, Grid, Shape Utilities (14)
# ---------------------------------------------------------------------------


def concat(tensors: Sequence[Any], dim: int = 0) -> Tensor:
    arrs = [_to_np(t) for t in tensors]
    return _wrap_like(_syn.concatenate(arrs, axis=int(dim)), tensors[0])


def hstack(tensors: Sequence[Any]) -> Tensor:
    return _wrap_like(_syn.hstack([_to_np(t) for t in tensors]), tensors[0])


def vstack(tensors: Sequence[Any]) -> Tensor:
    return _wrap_like(_syn.vstack([_to_np(t) for t in tensors]), tensors[0])


def dstack(tensors: Sequence[Any]) -> Tensor:
    return _wrap_like(_syn.dstack([_to_np(t) for t in tensors]), tensors[0])


def column_stack(tensors: Sequence[Any]) -> Tensor:
    return _wrap_like(_syn.column_stack([_to_np(t) for t in tensors]), tensors[0])


def row_stack(tensors: Sequence[Any]) -> Tensor:
    return vstack(tensors)


def meshgrid(*tensors: Any, indexing: str = "ij") -> Tuple[Tensor, ...]:
    if len(tensors) == 1 and isinstance(tensors[0], (list, tuple)):
        tensors = tuple(tensors[0])
    arrs = [_to_np(t) for t in tensors]
    grids = _syn.meshgrid(*arrs, indexing=indexing)
    dev = _tensor_device(tensors[0])
    return tuple(_from_np(g, device=dev) for g in grids)


def cartesian_prod(*tensors: Any) -> Tensor:
    arrs = [_to_np(t).reshape(-1) for t in tensors]
    if len(arrs) == 1:
        return _wrap_like(arrs[0], tensors[0])
    grids = _syn.meshgrid(*arrs, indexing="ij")
    out = _syn.stack([g.reshape(-1) for g in grids], axis=-1)
    return _wrap_like(out, tensors[0])


def broadcast_shapes(*shapes: Sequence[int]) -> Tuple[int, ...]:
    return tuple(_syn.broadcast_shapes(*shapes))


def broadcast_tensors(*tensors: Any) -> Tuple[Tensor, ...]:
    arrs = [_to_np(t) for t in tensors]
    bcast = _syn.broadcast_arrays(*arrs)
    return tuple(_from_np(a.copy(), device=_tensor_device(t)) for a, t in zip(bcast, tensors))


def rot90(input: Any, k: int = 1, dims: Tuple[int, int] = (0, 1)) -> Tensor:
    arr = _to_np(input)
    return _wrap_like(_syn.rot90(arr, k=int(k), axes=(int(dims[0]), int(dims[1]))).copy(), input)


def tile(input: Any, dims: Sequence[int]) -> Tensor:
    return _wrap_like(_syn.tile(_to_np(input), tuple(int(d) for d in dims)), input)


def repeat_interleave(input: Any, repeats: Any, dim: Optional[int] = None) -> Tensor:
    arr = _to_np(input)
    rep = _to_np(repeats).astype(_syn.int64) if isinstance(repeats, Tensor) else repeats
    if dim is None:
        return _wrap_like(_syn.repeat(arr.reshape(-1), rep), input)
    return _wrap_like(_syn.repeat(arr, rep, axis=_normalize_dim(dim, arr.ndim)), input)


def argwhere(input: Any) -> Tensor:
    return _from_np(_syn.argwhere(_to_np(input)).astype(_syn.int64), device=_tensor_device(input))


# ---------------------------------------------------------------------------
# 3. Linear Algebra, Math, NaN/Close Checks, Stats (27)
# ---------------------------------------------------------------------------


def matmul(a: Any, b: Any) -> Tensor:
    if isinstance(a, Tensor) and isinstance(b, Tensor) and a.dim() == 2 and b.dim() == 2:
        return a.matmul(b)
    return _wrap_like(_syn.matmul(_to_np(a), _to_np(b)), a)


def mm(a: Any, b: Any) -> Tensor:
    if isinstance(a, Tensor) and isinstance(b, Tensor):
        return a.matmul(b)
    return _wrap_like(_to_np(a) @ _to_np(b), a)


def mv(mat: Any, vec: Any) -> Tensor:
    return _wrap_like(_to_np(mat) @ _to_np(vec), mat)


def dot(a: Any, b: Any) -> Tensor:
    aa, bb = _to_np(a).reshape(-1), _to_np(b).reshape(-1)
    return _from_np(_syn.array([_syn.dot(aa, bb)], dtype=_syn.result_type(aa.dtype, bb.dtype)), device=_tensor_device(a))


def addmm(input: Any, mat1: Any, mat2: Any, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
    out = float(beta) * _to_np(input, dtype=_syn.float64) + float(alpha) * (_to_np(mat1, dtype=_syn.float64) @ _to_np(mat2, dtype=_syn.float64))
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def baddbmm(input: Any, batch1: Any, batch2: Any, beta: float = 1.0, alpha: float = 1.0) -> Tensor:
    out = float(beta) * _to_np(input, dtype=_syn.float64) + float(alpha) * _syn.matmul(_to_np(batch1, dtype=_syn.float64), _to_np(batch2, dtype=_syn.float64))
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def clamp(input: Any, min: Optional[float] = None, max: Optional[float] = None) -> Tensor:
    if isinstance(input, Tensor):
        return input.clamp(min, max)
    return _wrap_like(_syn.clip(_to_np(input), min, max), input)


clip = clamp


def isnan(input: Any) -> Tensor:
    return _from_np(_syn.isnan(_to_np(input)), device=_tensor_device(input))


def isinf(input: Any) -> Tensor:
    return _from_np(_syn.isinf(_to_np(input)), device=_tensor_device(input))


def isfinite(input: Any) -> Tensor:
    return _from_np(_syn.isfinite(_to_np(input)), device=_tensor_device(input))


def nan_to_num(input: Any, nan: float = 0.0, posinf: Optional[float] = None, neginf: Optional[float] = None) -> Tensor:
    arr = _to_np(input)
    out = _syn.nan_to_num(arr, nan=float(nan), posinf=posinf, neginf=neginf)
    return _wrap_like(out.astype(arr.dtype, copy=False), input)


def isclose(input: Any, other: Any, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> Tensor:
    return _from_np(_syn.isclose(_to_np(input), _to_np(other), rtol=rtol, atol=atol, equal_nan=equal_nan), device=_tensor_device(input))


def allclose(input: Any, other: Any, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> bool:
    return bool(_syn.allclose(_to_np(input), _to_np(other), rtol=rtol, atol=atol, equal_nan=equal_nan))


def equal(input: Any, other: Any) -> bool:
    a, b = _to_np(input), _to_np(other)
    return bool(a.shape == b.shape and _syn.array_equal(a, b))


def diag(input: Any, diagonal: int = 0) -> Tensor:
    return _wrap_like(_syn.diag(_to_np(input), k=int(diagonal)), input)


def diagonal(input: Any, offset: int = 0, dim1: int = 0, dim2: int = 1) -> Tensor:
    arr = _to_np(input)
    d1 = _normalize_dim(dim1, arr.ndim)
    d2 = _normalize_dim(dim2, arr.ndim)
    return _wrap_like(_syn.diagonal(arr, offset=int(offset), axis1=d1, axis2=d2).copy(), input)


def trace(input: Any) -> Tensor:
    arr = _to_np(input)
    return _from_np(_syn.array([_syn.trace(arr)], dtype=arr.dtype), device=_tensor_device(input))


def quantile(input: Any, q: Any, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
    arr = _to_np(input, dtype=_syn.float64)
    qv = _to_np(q, dtype=_syn.float64) if isinstance(q, Tensor) else q
    out = _syn.quantile(arr, qv, axis=dim, keepdims=keepdim)
    return _from_np(_syn.asarray(out, dtype=_syn.float32), device=_tensor_device(input))


def nanmean(input: Any, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
    arr = _to_np(input, dtype=_syn.float64)
    out = _syn.nanmean(arr, axis=dim, keepdims=keepdim)
    return _from_np(_syn.asarray(out, dtype=_syn.float32), device=_tensor_device(input))


def nansum(input: Any, dim: Optional[int] = None, keepdim: bool = False) -> Tensor:
    arr = _to_np(input, dtype=_syn.float64)
    out = _syn.nansum(arr, axis=dim, keepdims=keepdim)
    return _from_np(_syn.asarray(out, dtype=_syn.float32), device=_tensor_device(input))


def std_mean(input: Any, dim: Optional[int] = None, correction: int = 1, keepdim: bool = False) -> Tuple[Tensor, Tensor]:
    arr = _to_np(input, dtype=_syn.float64)
    s = _syn.std(arr, axis=dim, ddof=int(correction), keepdims=keepdim)
    m = _syn.mean(arr, axis=dim, keepdims=keepdim)
    dev = _tensor_device(input)
    return _from_np(_syn.asarray(s, dtype=_syn.float32), device=dev), _from_np(_syn.asarray(m, dtype=_syn.float32), device=dev)


def var_mean(input: Any, dim: Optional[int] = None, correction: int = 1, keepdim: bool = False) -> Tuple[Tensor, Tensor]:
    arr = _to_np(input, dtype=_syn.float64)
    v = _syn.var(arr, axis=dim, ddof=int(correction), keepdims=keepdim)
    m = _syn.mean(arr, axis=dim, keepdims=keepdim)
    dev = _tensor_device(input)
    return _from_np(_syn.asarray(v, dtype=_syn.float32), device=dev), _from_np(_syn.asarray(m, dtype=_syn.float32), device=dev)


def cov(input: Any, correction: int = 1) -> Tensor:
    arr = _to_np(input, dtype=_syn.float64)
    out = _syn.cov(arr, ddof=int(correction))
    return _from_np(_syn.asarray(out, dtype=_syn.float32), device=_tensor_device(input))


def corrcoef(input: Any) -> Tensor:
    arr = _to_np(input, dtype=_syn.float64)
    out = _syn.corrcoef(arr)
    return _from_np(_syn.asarray(out, dtype=_syn.float32), device=_tensor_device(input))


def diff(input: Any, n: int = 1, dim: int = -1, prepend: Any = None, append: Any = None) -> Tensor:
    arr = _to_np(input)
    d = _normalize_dim(dim, arr.ndim)
    kw: dict[str, Any] = {"n": int(n), "axis": d}
    if prepend is not None:
        kw["prepend"] = _to_np(prepend)
    if append is not None:
        kw["append"] = _to_np(append)
    return _wrap_like(_syn.diff(arr, **kw), input)


def trapezoid(y: Any, x: Any = None, dx: float = 1.0, dim: int = -1) -> Tensor:
    from synop.ops.stats_random import trapz
    return trapz(y, x=x, dx=dx, dim=dim)


# ---------------------------------------------------------------------------
# 4. Serialization (`save` / `load`) & Grad Contexts (5)
# ---------------------------------------------------------------------------


def _serialize_obj(obj: Any) -> Any:
    if isinstance(obj, Tensor):
        return {"__synop_tensor__": True, "data": _to_np(obj).copy(), "device": _tensor_device(obj)}
    if isinstance(obj, dict):
        return {k: _serialize_obj(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_serialize_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_serialize_obj(v) for v in obj)
    return obj


def _deserialize_obj(obj: Any, map_location: Optional[str] = None) -> Any:
    if isinstance(obj, dict) and obj.get("__synop_tensor__") is True:
        dev = str(map_location) if map_location is not None else "cpu"
        return _from_np(obj["data"], device=dev)
    if isinstance(obj, dict):
        return {k: _deserialize_obj(v, map_location) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_deserialize_obj(v, map_location) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_deserialize_obj(v, map_location) for v in obj)
    return obj


def save(obj: Any, f: Any) -> None:
    payload = _serialize_obj(obj)
    if hasattr(f, "write"):
        pickle.dump(payload, f)
    else:
        with open(f, "wb") as fp:
            pickle.dump(payload, fp)


def load(f: Any, map_location: Optional[str] = None) -> Any:
    """Loads SynOP checkpoints, PyTorch `.pt`/`.pth` ZIP checkpoints (zero-dependency), or `.safetensors` files."""
    from synop.io_pytorch import is_pytorch_zip_checkpoint, load_pytorch_checkpoint

    if isinstance(f, str) and f.endswith(".safetensors"):
        from synop.hf_loader import load_safetensors_file
        return load_safetensors_file(f, device=str(map_location) if map_location is not None else "cpu")
    if is_pytorch_zip_checkpoint(f):
        return load_pytorch_checkpoint(f, map_location=map_location)
    if hasattr(f, "read"):
        payload = pickle.load(f)
    else:
        with open(f, "rb") as fp:
            payload = pickle.load(fp)
    return _deserialize_obj(payload, map_location=map_location)


def inference_mode(mode: bool = True):
    return no_grad() if mode else contextlib.nullcontext()


@contextlib.contextmanager
def enable_grad() -> Iterator[None]:
    yield


def set_grad_enabled(mode: bool):
    return enable_grad() if mode else no_grad()


__all__ = [
    "as_tensor", "from_numpy", "is_tensor",
    "zeros", "zeros_like", "ones", "ones_like", "full", "full_like", "empty", "empty_like",
    "arange", "linspace", "logspace", "eye", "rand", "randn", "randint", "randperm", "manual_seed",
    "concat", "hstack", "vstack", "dstack", "column_stack", "row_stack",
    "meshgrid", "cartesian_prod", "broadcast_tensors", "broadcast_shapes",
    "rot90", "tile", "repeat_interleave", "argwhere",
    "matmul", "mm", "mv", "dot", "addmm", "baddbmm",
    "clamp", "clip", "isnan", "isinf", "isfinite", "nan_to_num",
    "allclose", "isclose", "equal", "diag", "diagonal", "trace",
    "quantile", "nanmean", "nansum", "std_mean", "var_mean", "cov", "corrcoef", "diff", "trapezoid",
    "save", "load", "inference_mode", "enable_grad", "set_grad_enabled",
]
