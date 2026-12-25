"""SynOP Native N-Dimensional Array Core (`synop._nd.core`) — 100% NumPy-free.

Provides SynOP's own typed multi-dimensional array (`SynArray`), dtype system
(`SynDType`), full N-D broadcasting, arbitrary slicing/fancy/boolean indexing,
and zero-NumPy binary bridging to/from Rust `synop._core.Tensor`.
"""

from __future__ import annotations

import cmath
import math
import struct
from typing import Any, Iterable, List, Optional, Sequence, Tuple, Union

from synop import _core

pi = math.pi
inf = math.inf
nan = math.nan
newaxis = None


# ---------------------------------------------------------------------------
# 1. DType System
# ---------------------------------------------------------------------------

class generic:
    pass


class floating(generic):
    pass


class integer(generic):
    pass


class complexfloating(generic):
    pass


class SynDType:
    """SynOP native scalar dtype descriptor matching Rust `ScalarDType`."""

    __slots__ = ("name", "synop_name", "kind", "itemsize", "struct_fmt", "category", "rank")

    def __init__(
        self,
        name: str,
        synop_name: str,
        kind: str,
        itemsize: int,
        struct_fmt: str,
        category: type,
        rank: int,
    ) -> None:
        self.name = name
        self.synop_name = synop_name
        self.kind = kind  # 'b', 'i', 'u', 'f', 'c'
        self.itemsize = itemsize
        self.struct_fmt = struct_fmt
        self.category = category
        self.rank = rank

    def __call__(self, val: Any) -> Any:
        return self.cast_scalar(val)

    def cast_scalar(self, v: Any) -> Any:
        if isinstance(v, SynArray):
            return v.astype(self)
        if self.kind == "b":
            return bool(v)
        if self.kind == "c":
            c = complex(v)
            if self.name == "complex64":
                r = struct.unpack("<f", struct.pack("<f", c.real))[0]
                im = struct.unpack("<f", struct.pack("<f", c.imag))[0]
                return complex(r, im)
            return c
        if self.kind == "f":
            fv = float(v.real) if isinstance(v, complex) else float(v)
            if self.name == "float16":
                try:
                    return struct.unpack("<e", struct.pack("<e", fv))[0]
                except OverflowError:
                    return math.copysign(math.inf, fv)
            if self.name == "float32":
                try:
                    return struct.unpack("<f", struct.pack("<f", fv))[0]
                except OverflowError:
                    return math.copysign(math.inf, fv)
            return fv
        # integer / unsigned integer
        if isinstance(v, complex):
            iv = int(v.real)
        elif isinstance(v, float) and (math.isnan(v) or math.isinf(v)):
            iv = 0
        else:
            iv = int(v)
        bits = self.itemsize * 8
        if self.kind == "u":
            return iv & ((1 << bits) - 1)
        mask = (1 << bits) - 1
        iv &= mask
        if iv >= (1 << (bits - 1)):
            iv -= (1 << bits)
        return iv

    def __repr__(self) -> str:
        return f"dtype('{self.name}')"

    def __str__(self) -> str:
        return self.name

    def __eq__(self, other: object) -> bool:
        if isinstance(other, SynDType):
            return self.name == other.name
        if isinstance(other, str):
            s = other.strip().lower()
            if s in ("bf16", "bfloat16"):
                return False
            try:
                return self.name == dtype(other).name
            except Exception:
                return False
        if isinstance(other, type):
            if other is bool and self.name == "bool":
                return True
            if other is float and self.name == "float64":
                return True
            if other is int and self.name == "int64":
                return True
            if other is complex and self.name == "complex128":
                return True
        return False

    def __hash__(self) -> int:
        return hash(self.name)


bool_ = SynDType("bool", "bool", "b", 1, "?", generic, 0)
int8 = SynDType("int8", "int8", "i", 1, "b", integer, 1)
uint8 = SynDType("uint8", "uint8", "u", 1, "B", integer, 1)
int16 = SynDType("int16", "int16", "i", 2, "h", integer, 2)
uint16 = SynDType("uint16", "uint16", "u", 2, "H", integer, 2)
int32 = SynDType("int32", "int32", "i", 4, "i", integer, 3)
uint32 = SynDType("uint32", "uint32", "u", 4, "I", integer, 3)
int64 = SynDType("int64", "int64", "i", 8, "q", integer, 4)
uint64 = SynDType("uint64", "uint64", "u", 8, "Q", integer, 4)
float16 = SynDType("float16", "float16", "f", 2, "e", floating, 5)
float32 = SynDType("float32", "float32", "f", 4, "f", floating, 6)
float64 = SynDType("float64", "float64", "f", 8, "d", floating, 7)
complex64 = SynDType("complex64", "complex64", "c", 8, "ff", complexfloating, 8)
complex128 = SynDType("complex128", "complex128", "c", 16, "dd", complexfloating, 9)

_DTYPE_MAP = {
    "bool": bool_,
    "bool_": bool_,
    "?": bool_,
    "b1": bool_,
    "int8": int8,
    "i1": int8,
    "i8": int8,
    "uint8": uint8,
    "u1": uint8,
    "u8": uint8,
    "int16": int16,
    "i2": int16,
    "i16": int16,
    "uint16": uint16,
    "u2": uint16,
    "u16": uint16,
    "int32": int32,
    "i4": int32,
    "i32": int32,
    "uint32": uint32,
    "u4": uint32,
    "u32": uint32,
    "int64": int64,
    "i8_": int64,
    "i64": int64,
    "long": int64,
    "uint64": uint64,
    "u8_": uint64,
    "u64": uint64,
    "float16": float16,
    "f2": float16,
    "f16": float16,
    "fp16": float16,
    "half": float16,
    "bfloat16": float32,  # unpacked to f32 for host arithmetic
    "bf16": float32,
    "float32": float32,
    "f4": float32,
    "f32": float32,
    "fp32": float32,
    "float": float64,
    "float64": float64,
    "f8": float64,
    "f64": float64,
    "fp64": float64,
    "double": float64,
    "complex64": complex64,
    "c8": complex64,
    "c64": complex64,
    "complex128": complex128,
    "c16": complex128,
    "c128": complex128,
    "complex": complex128,
}


def dtype(spec: Any) -> SynDType:
    if isinstance(spec, SynDType):
        return spec
    if spec is None:
        return float64
    if spec is bool:
        return bool_
    if spec is int:
        return int64
    if spec is float:
        return float64
    if spec is complex:
        return complex128
    if isinstance(spec, str):
        s = spec.strip().lower().lstrip("<>=|")
        # Distinguish numpy typestrs like 'i8' (8-byte int = int64) vs SynOP 'i8' (8-bit int)
        if spec.startswith(("<", ">", "|", "=")):
            typestr_map = {
                "b1": bool_, "?": bool_,
                "i1": int8, "u1": uint8,
                "i2": int16, "u2": uint16,
                "i4": int32, "u4": uint32,
                "i8": int64, "u8": uint64,
                "f2": float16, "f4": float32, "f8": float64,
                "c8": complex64, "c16": complex128,
            }
            if s in typestr_map:
                return typestr_map[s]
        if s in _DTYPE_MAP:
            return _DTYPE_MAP[s]
    # External numpy.dtype / torch.dtype duck-typing without importing numpy/torch
    name = getattr(spec, "name", None)
    if isinstance(name, str):
        return dtype(name)
    s = str(spec).replace("torch.", "").replace("numpy.", "").replace("<class '", "").replace("'>", "")
    if s in _DTYPE_MAP:
        return _DTYPE_MAP[s]
    raise ValueError(f"Unsupported SynOP dtype: {spec!r}")


def issubdtype(dt: Any, cat: Any) -> bool:
    d = dtype(dt)
    if isinstance(cat, SynDType):
        return d == cat
    if cat is generic:
        return True
    if cat is floating:
        return d.kind == "f"
    if cat is integer:
        return d.kind in ("i", "u")
    if cat is complexfloating:
        return d.kind == "c"
    if cat is bool or cat is bool_:
        return d.kind == "b"
    if cat is float:
        return d.kind == "f"
    if cat is int:
        return d.kind in ("i", "u")
    if cat is complex:
        return d.kind == "c"
    return False


def result_type(*args: Any) -> SynDType:
    dts: List[SynDType] = []
    for a in args:
        if isinstance(a, SynDType):
            dts.append(a)
        elif isinstance(a, SynArray):
            dts.append(a.dtype)
        elif isinstance(a, bool):
            dts.append(bool_)
        elif isinstance(a, int):
            dts.append(int64)
        elif isinstance(a, float):
            dts.append(float64)
        elif isinstance(a, complex):
            dts.append(complex128)
        else:
            dts.append(dtype(a))
    if not dts:
        return float64
    res = dts[0]
    for d in dts[1:]:
        if d == res:
            continue
        if res.kind == "c" or d.kind == "c":
            if res == complex128 or d == complex128 or res == float64 or d == float64 or res.itemsize >= 8 or d.itemsize >= 8:
                res = complex128
            else:
                res = complex64
        elif res.kind == "f" or d.kind == "f":
            if res == float64 or d == float64:
                res = float64
            elif res == float32 or d == float32 or (res.kind in ("i", "u") and res.itemsize >= 4) or (d.kind in ("i", "u") and d.itemsize >= 4):
                res = float32
            else:
                res = float16
        elif res.kind == "b":
            res = d
        elif d.kind == "b":
            pass
        else:
            # integer promotion
            if res.kind == d.kind:
                res = d if d.itemsize > res.itemsize else res
            else:
                # signed + unsigned -> signed of next size up
                sz = max(res.itemsize, d.itemsize)
                if sz < 2:
                    res = int16
                elif sz < 4:
                    res = int32
                else:
                    res = int64
    return res


class _FInfo:
    """Floating-point limits backed by L0 Rust `_core.dtype.FloatSpec` & `float_spec_limits`."""

    __slots__ = ("eps", "min", "max", "tiny", "bits")

    def __init__(self, dt: SynDType) -> None:
        if dt == float16:
            spec = _core.dtype.FloatSpec.f16()
            lim = _core.dtype.float_spec_limits(spec)
            self.bits = int(lim["total_bits"])
            self.max = float(spec.decode_f32(int(lim["max_finite_bits"])))
            self.min = float(spec.decode_f32(int(lim["lowest_finite_bits"])))
            self.tiny = float(spec.decode_f32(int(lim["min_normal_bits"])))
            self.eps = float(2.0 ** (-int(spec.mantissa_bits)))
        elif dt == float32 or dt == complex64:
            spec = _core.dtype.FloatSpec.f32()
            lim = _core.dtype.float_spec_limits(spec)
            self.bits = int(lim["total_bits"])
            self.max = float(spec.decode_f32(int(lim["max_finite_bits"])))
            self.min = float(spec.decode_f32(int(lim["lowest_finite_bits"])))
            self.tiny = float(spec.decode_f32(int(lim["min_normal_bits"])))
            self.eps = float(2.0 ** (-int(spec.mantissa_bits)))
        else:
            spec = _core.dtype.FloatSpec.f64()
            self.bits = int(spec.total_bits)
            self.eps = float(2.0 ** (-int(spec.mantissa_bits)))
            self.max = 1.7976931348623157e308
            self.min = -1.7976931348623157e308
            self.tiny = 2.2250738585072014e-308


def finfo(dt: Any) -> _FInfo:
    return _FInfo(dtype(dt))


# ---------------------------------------------------------------------------
# 2. Shape, Stride & Broadcast Utilities
# ---------------------------------------------------------------------------

def _numel(shape: Tuple[int, ...]) -> int:
    n = 1
    for s in shape:
        n *= s
    return n


def _strides(shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    if len(shape) == 1:
        return (1,)
    if len(shape) <= 5 and all(s > 0 for s in shape):
        _, st = _core.tensor.contiguous_shape_strides(list(shape))
        return tuple(int(v) for v in st)
    st = [1] * len(shape)
    for i in range(len(shape) - 2, -1, -1):
        st[i] = st[i + 1] * shape[i + 1]
    return tuple(st)


def _unravel(flat_idx: int, shape: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shape:
        return ()
    coords = [0] * len(shape)
    rem = flat_idx
    for i in range(len(shape) - 1, -1, -1):
        s = shape[i]
        coords[i] = rem % s
        rem //= s
    return tuple(coords)


def _ravel(coords: Sequence[int], strides: Tuple[int, ...]) -> int:
    idx = 0
    for c, st in zip(coords, strides):
        idx += c * st
    return idx


def broadcast_shapes(*shapes: Tuple[int, ...]) -> Tuple[int, ...]:
    if not shapes:
        return ()
    max_nd = max(len(s) for s in shapes)
    out = [1] * max_nd
    for s in shapes:
        pad = max_nd - len(s)
        for i, d in enumerate(s):
            o = out[pad + i]
            if o == 1:
                out[pad + i] = d
            elif d != 1 and d != o:
                raise ValueError(f"Operands could not be broadcast together with shapes {shapes}")
    return tuple(out)


def _bcast_strides(src_shape: Tuple[int, ...], dst_shape: Tuple[int, ...]) -> Tuple[int, ...]:
    src_st = _strides(src_shape)
    pad = len(dst_shape) - len(src_shape)
    out = [0] * len(dst_shape)
    for i in range(len(src_shape)):
        out[pad + i] = 0 if src_shape[i] == 1 else src_st[i]
    return tuple(out)


def _safe_div(a: Any, b: Any) -> Any:
    if isinstance(a, complex) or isinstance(b, complex):
        try:
            return complex(a) / complex(b)
        except ZeroDivisionError:
            return complex(math.nan, math.nan)
    fa, fb = float(a), float(b)
    if fb == 0.0:
        if fa == 0.0 or math.isnan(fa):
            return math.nan
        return math.copysign(math.inf, fa * (1.0 if math.copysign(1.0, fb) >= 0 else -1.0))
    return fa / fb


def _safe_pow(a: Any, b: Any) -> Any:
    if isinstance(a, complex) or isinstance(b, complex):
        return complex(a) ** complex(b)
    try:
        r = a ** b
        if isinstance(r, complex):
            return math.nan
        return r
    except ZeroDivisionError:
        return math.inf
    except OverflowError:
        return math.inf
    except ValueError:
        return math.nan


def _pack_values(data: List[Any], dt: SynDType) -> bytes:
    n = len(data)
    if n == 0:
        return b""
    if dt.kind == "c":
        sub = "f" if dt == complex64 else "d"
        flat = []
        for v in data:
            c = complex(v)
            flat.append(c.real)
            flat.append(c.imag)
        return struct.pack(f"<{2 * n}{sub}", *flat)
    if dt.kind == "b":
        return bytes(1 if v else 0 for v in data)
    if dt.kind == "f":
        vals = [float(v.real) if isinstance(v, complex) else float(v) for v in data]
        try:
            return struct.pack(f"<{n}{dt.struct_fmt}", *vals)
        except OverflowError:
            clamped = []
            for v in vals:
                try:
                    struct.pack(f"<{dt.struct_fmt}", v)
                    clamped.append(v)
                except OverflowError:
                    clamped.append(math.copysign(math.inf, v))
            return struct.pack(f"<{n}{dt.struct_fmt}", *clamped)
    # integer
    vals = [dt.cast_scalar(v) for v in data]
    return struct.pack(f"<{n}{dt.struct_fmt}", *vals)


def _unpack_bytes(raw: bytes, dt: SynDType, count: int = -1) -> List[Any]:
    itemsize = dt.itemsize
    n = (len(raw) // itemsize) if count < 0 else int(count)
    if n == 0:
        return []
    buf = raw[: n * itemsize]
    if dt.kind == "c":
        sub = "f" if dt == complex64 else "d"
        floats = struct.unpack(f"<{2 * n}{sub}", buf)
        return [complex(floats[2 * i], floats[2 * i + 1]) for i in range(n)]
    if dt.kind == "b":
        return [b != 0 for b in buf]
    return list(struct.unpack(f"<{n}{dt.struct_fmt}", buf))


class _Flags:
    writeable = True
    c_contiguous = True


# ---------------------------------------------------------------------------
# 3. SynArray (SynOP Native N-D Array)
# ---------------------------------------------------------------------------

class SynArray:
    """SynOP native multi-dimensional array with zero NumPy dependency."""

    __slots__ = ("_data", "_shape", "_dtype")

    def __init__(self, data: List[Any], shape: Tuple[int, ...], dt: SynDType) -> None:
        self._data = data
        self._shape = tuple(int(s) for s in shape)
        self._dtype = dt

    @property
    def shape(self) -> Tuple[int, ...]:
        return self._shape

    @property
    def ndim(self) -> int:
        return len(self._shape)

    @property
    def size(self) -> int:
        return len(self._data)

    @property
    def dtype(self) -> SynDType:
        return self._dtype

    @property
    def itemsize(self) -> int:
        return self._dtype.itemsize

    @property
    def flags(self) -> _Flags:
        return _Flags()

    @property
    def T(self) -> "SynArray":
        if self.ndim < 2:
            return self.copy()
        return self.transpose(*reversed(range(self.ndim)))

    @property
    def real(self) -> "SynArray":
        if self._dtype.kind != "c":
            return self.copy()
        dt = float32 if self._dtype == complex64 else float64
        return SynArray([v.real for v in self._data], self._shape, dt)

    @property
    def imag(self) -> "SynArray":
        if self._dtype.kind != "c":
            dt = float32 if self._dtype == float32 else float64
            return SynArray([0.0] * len(self._data), self._shape, dt)
        dt = float32 if self._dtype == complex64 else float64
        return SynArray([v.imag for v in self._data], self._shape, dt)

    def conj(self) -> "SynArray":
        if self._dtype.kind != "c":
            return self.copy()
        return SynArray([v.conjugate() for v in self._data], self._shape, self._dtype)

    def copy(self) -> "SynArray":
        return SynArray(list(self._data), self._shape, self._dtype)

    def fill(self, value: Any) -> None:
        v = self._dtype.cast_scalar(value)
        self._data[:] = [v] * len(self._data)

    def astype(self, dt: Any, copy: bool = True) -> "SynArray":
        target = dtype(dt)
        if target == self._dtype:
            return self.copy() if copy else self
        cast_fn = target.cast_scalar
        return SynArray([cast_fn(v) for v in self._data], self._shape, target)

    def tobytes(self) -> bytes:
        return _pack_values(self._data, self._dtype)

    def view(self, dt: Any) -> "SynArray":
        target = dtype(dt)
        raw = self.tobytes()
        if not self._shape:
            vals = _unpack_bytes(raw, target, 1)
            return SynArray(vals, (), target)
        last = self._shape[-1] * self._dtype.itemsize
        if last % target.itemsize != 0:
            raise ValueError("Incompatible view dtype size")
        new_shape = self._shape[:-1] + (last // target.itemsize,)
        vals = _unpack_bytes(raw, target, _numel(new_shape))
        return SynArray(vals, new_shape, target)

    def reshape(self, *shape: Any) -> "SynArray":
        if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
            dims = list(shape[0])
        else:
            dims = list(shape)
        neg_idx = -1
        known = 1
        for i, d in enumerate(dims):
            d = int(d)
            dims[i] = d
            if d == -1:
                if neg_idx != -1:
                    raise ValueError("Only one unknown dimension allowed in reshape")
                neg_idx = i
            else:
                known *= d
        total = len(self._data)
        if neg_idx != -1:
            if known == 0:
                dims[neg_idx] = 0
            else:
                if total % known != 0:
                    raise ValueError(f"Cannot reshape array of size {total} into shape {tuple(dims)}")
                dims[neg_idx] = total // known
        elif known != total:
            raise ValueError(f"Cannot reshape array of size {total} into shape {tuple(dims)}")
        return SynArray(list(self._data), tuple(dims), self._dtype)

    def ravel(self) -> "SynArray":
        return SynArray(list(self._data), (len(self._data),), self._dtype)

    def flatten(self) -> "SynArray":
        return self.ravel()

    def transpose(self, *axes: Any) -> "SynArray":
        if not axes or (len(axes) == 1 and axes[0] is None):
            perm = tuple(reversed(range(self.ndim)))
        elif len(axes) == 1 and isinstance(axes[0], (tuple, list)):
            perm = tuple(int(a) % self.ndim for a in axes[0])
        else:
            perm = tuple(int(a) % self.ndim for a in axes)
        new_shape = tuple(self._shape[a] for a in perm)
        n = len(self._data)
        if n == 0 or perm == tuple(range(self.ndim)):
            return SynArray(list(self._data), new_shape, self._dtype)
        src_st = _strides(self._shape)
        mapped_st = tuple(src_st[a] for a in perm)
        out = [None] * n
        for idx in range(n):
            coords = _unravel(idx, new_shape)
            s_idx = _ravel(coords, mapped_st)
            out[idx] = self._data[s_idx]
        return SynArray(out, new_shape, self._dtype)

    def swapaxes(self, axis1: int, axis2: int) -> "SynArray":
        a1 = axis1 + self.ndim if axis1 < 0 else axis1
        a2 = axis2 + self.ndim if axis2 < 0 else axis2
        perm = list(range(self.ndim))
        perm[a1], perm[a2] = perm[a2], perm[a1]
        return self.transpose(perm)

    def squeeze(self, axis: Optional[Union[int, Tuple[int, ...]]] = None) -> "SynArray":
        if axis is None:
            new_shape = tuple(s for s in self._shape if s != 1)
        else:
            axes = (axis,) if isinstance(axis, int) else tuple(axis)
            norm = {a + self.ndim if a < 0 else a for a in axes}
            for a in norm:
                if self._shape[a] != 1:
                    raise ValueError(f"Cannot squeeze axis {a} with size {self._shape[a]}")
            new_shape = tuple(s for i, s in enumerate(self._shape) if i not in norm)
        return SynArray(list(self._data), new_shape, self._dtype)

    def item(self) -> Any:
        if len(self._data) != 1:
            raise ValueError("Can only convert an array of size 1 to a Python scalar")
        return self._data[0]

    def tolist(self) -> Any:
        if not self._shape:
            return self._data[0]
        def _build(offset: int, dim: int) -> Any:
            s = self._shape[dim]
            if dim == self.ndim - 1:
                return list(self._data[offset : offset + s])
            stride = _numel(self._shape[dim + 1 :])
            return [_build(offset + i * stride, dim + 1) for i in range(s)]
        return _build(0, 0)

    def __len__(self) -> int:
        if not self._shape:
            raise TypeError("len() of unsized object")
        return self._shape[0]

    def __iter__(self):
        if not self._shape:
            raise TypeError("iteration over a 0-d array")
        for i in range(self._shape[0]):
            yield self[i]

    def __float__(self) -> float:
        return float(self.item())

    def __int__(self) -> int:
        return int(self.item())

    def __bool__(self) -> bool:
        return bool(self.item())

    def __complex__(self) -> complex:
        return complex(self.item())

    def __repr__(self) -> str:
        return f"SynArray(shape={self._shape}, dtype={self._dtype.name}, data={self.tolist()!r})"

    # ------------------------------------------------------------------
    # Native Rust Tensor Bridge (ZERO NumPy)
    # ------------------------------------------------------------------
    def to_synop_tensor(self, device: str = "cpu", out_dtype: Optional[Any] = None) -> _core.Tensor:
        shape = list(self._shape) if self._shape else [1]
        raw = self.tobytes()
        dev = None if (not device or device == "cpu") else device
        t = _core.Tensor.from_bytes(raw, shape, self._dtype.synop_name, dev)
        if out_dtype is not None and hasattr(t, "cast"):
            try:
                t = t.cast(out_dtype)
            except Exception:
                pass
        return t

    @classmethod
    def from_synop_tensor(cls, t: _core.Tensor) -> "SynArray":
        dev = str(getattr(t, "device", "cpu"))
        t_cpu = t.cpu() if dev.startswith("cuda") else t
        dt_str = str(t_cpu.dtype).lower()
        shape = tuple(int(s) for s in t_cpu.shape)
        if dt_str in ("bfloat16", "bf16"):
            raw = t_cpu.to_bytes()
            n = _numel(shape)
            u16 = struct.unpack(f"<{n}H", raw)
            f32_bytes = b"".join(struct.pack("<I", u << 16) for u in u16)
            vals = list(struct.unpack(f"<{n}f", f32_bytes))
            return cls(vals, shape, float32)
        dt = dtype(dt_str)
        raw = t_cpu.to_bytes()
        vals = _unpack_bytes(raw, dt, _numel(shape))
        return cls(vals, shape, dt)

    # ------------------------------------------------------------------
    # Full N-D Indexing (__getitem__ / __setitem__)
    # ------------------------------------------------------------------
    def _parse_index(self, key: Any) -> Tuple[List[int], Tuple[int, ...], bool]:
        """Resolves arbitrary NumPy-compatible index into `(flat_indices, out_shape, is_scalar)`."""
        if not isinstance(key, tuple):
            keys = (key,)
        else:
            keys = key

        # Expand Ellipsis (must use identity `is`, never `in`/`==` on SynArray!)
        el_positions = [i for i, k in enumerate(keys) if k is Ellipsis]
        if el_positions:
            el_pos = el_positions[0]
            non_none = sum(1 for k in keys if k is not None and k is not Ellipsis)
            fill = max(0, self.ndim - non_none)
            keys = keys[:el_pos] + (slice(None),) * fill + keys[el_pos + 1 :]

        # Single full-shape boolean mask fast path
        if len(keys) == 1 and isinstance(keys[0], SynArray) and keys[0].dtype == bool_:
            mask = keys[0]
            if mask.shape == self._shape:
                flat_ids = [i for i, m in enumerate(mask._data) if m]
                return flat_ids, (len(flat_ids),), False
            # Partial leading bool mask (e.g. mask.ndim < self.ndim)
            lead_n = _numel(mask.shape)
            tail_shape = self._shape[mask.ndim :]
            tail_n = _numel(tail_shape)
            flat_ids = []
            true_cnt = 0
            for i, m in enumerate(mask._data):
                if m:
                    true_cnt += 1
                    base = i * tail_n
                    flat_ids.extend(range(base, base + tail_n))
            return flat_ids, (true_cnt,) + tail_shape, False

        # Pad trailing dimensions with slice(None)
        dim_keys: List[Any] = []
        used_dims = 0
        for k in keys:
            if k is None:
                dim_keys.append(None)
            elif isinstance(k, SynArray) and k.dtype == bool_:
                dim_keys.append(k)
                used_dims += k.ndim
            else:
                dim_keys.append(k)
                used_dims += 1
        while used_dims < self.ndim:
            dim_keys.append(slice(None))
            used_dims += 1

        # Classify each dim key: basic (int/slice/None) vs fancy (array/list)
        has_fancy = any(
            isinstance(k, (SynArray, list)) for k in dim_keys
        )
        src_st = _strides(self._shape)

        if not has_fancy:
            out_shape: List[int] = []
            axis_ranges: List[Tuple[int, List[int]]] = []
            cur_dim = 0
            for k in dim_keys:
                if k is None:
                    out_shape.append(1)
                    axis_ranges.append((0, [0]))
                elif isinstance(k, int):
                    s = self._shape[cur_dim]
                    idx = k + s if k < 0 else k
                    if idx < 0 or idx >= s:
                        raise IndexError(f"Index {k} out of bounds for axis {cur_dim} with size {s}")
                    axis_ranges.append((src_st[cur_dim], [idx]))
                    cur_dim += 1
                elif isinstance(k, slice):
                    s = self._shape[cur_dim]
                    rng = list(range(*k.indices(s)))
                    out_shape.append(len(rng))
                    axis_ranges.append((src_st[cur_dim], rng))
                    cur_dim += 1
                else:
                    raise IndexError(f"Unsupported index type: {type(k)}")
            if not out_shape:
                flat = sum(st * rng[0] for st, rng in axis_ranges)
                return [flat], (), True
            # Cartesian product of axis_ranges
            offsets = [0]
            for st, rng in axis_ranges:
                if len(rng) == 1:
                    delta = st * rng[0]
                    if delta != 0:
                        offsets = [o + delta for o in offsets]
                else:
                    offsets = [o + st * v for o in offsets for v in rng]
            return offsets, tuple(out_shape), False

        # General fancy + basic indexing
        # Convert boolean arrays inside tuple into integer index arrays via argwhere
        norm_keys: List[Tuple[str, Any, int]] = []  # (kind, obj, src_dim)
        cur_dim = 0
        fancy_arrays: List[SynArray] = []
        fancy_positions: List[int] = []
        for k in dim_keys:
            if k is None:
                norm_keys.append(("none", None, -1))
            elif isinstance(k, int):
                s = self._shape[cur_dim]
                idx = k + s if k < 0 else k
                if idx < 0 or idx >= s:
                    raise IndexError(f"Index {k} out of bounds for axis {cur_dim} with size {s}")
                norm_keys.append(("int", idx, cur_dim))
                cur_dim += 1
            elif isinstance(k, slice):
                s = self._shape[cur_dim]
                rng = list(range(*k.indices(s)))
                norm_keys.append(("slice", rng, cur_dim))
                cur_dim += 1
            elif isinstance(k, SynArray) and k.dtype == bool_:
                # Convert nd bool mask to nd integer index arrays
                nd = k.ndim
                coords_per_dim = [[] for _ in range(nd)]
                for fi, m in enumerate(k._data):
                    if m:
                        c = _unravel(fi, k.shape)
                        for d_i in range(nd):
                            coords_per_dim[d_i].append(c[d_i])
                for d_i in range(nd):
                    arr_i = SynArray(coords_per_dim[d_i], (len(coords_per_dim[d_i]),), int64)
                    fancy_positions.append(len(norm_keys))
                    fancy_arrays.append(arr_i)
                    norm_keys.append(("fancy", arr_i, cur_dim + d_i))
                cur_dim += nd
            else:
                arr_i = asarray(k, dtype=int64)
                fancy_positions.append(len(norm_keys))
                fancy_arrays.append(arr_i)
                norm_keys.append(("fancy", arr_i, cur_dim))
                cur_dim += 1

        # Broadcast all fancy arrays together
        bshape = broadcast_shapes(*(a.shape for a in fancy_arrays))
        bfancy = [broadcast_to(a, bshape) for a in fancy_arrays]
        bf_map = {pos: bf for pos, bf in zip(fancy_positions, bfancy)}

        # Exact advanced-indexing placement rule: both `int` and `fancy` are advanced indices;
        # if a `slice` separates any two advanced indices, broadcast fancy dims move to the front.
        adv_positions = [i for i, (kd, _, _) in enumerate(norm_keys) if kd in ("int", "fancy")]
        contiguous_fancy = (max(adv_positions) - min(adv_positions) + 1 == len(adv_positions))
        first_fancy_pos = min(fancy_positions)

        # Build output dimension slots: each slot is ('fancy_all',) or ('slice', rng, dim) or ('none',)
        slots: List[Tuple[str, Any, int]] = []
        fancy_inserted = False
        if not contiguous_fancy:
            slots.append(("fancy_all", None, -1))
            fancy_inserted = True
        for i, (kd, obj, sdim) in enumerate(norm_keys):
            if kd == "fancy":
                if not fancy_inserted and i == first_fancy_pos:
                    slots.append(("fancy_all", None, -1))
                    fancy_inserted = True
            elif kd == "slice":
                slots.append(("slice", obj, sdim))
            elif kd == "none":
                slots.append(("none", None, -1))

        # Assemble output shape
        out_shape_list: List[int] = []
        for sk, sobj, _ in slots:
            if sk == "fancy_all":
                out_shape_list.extend(bshape)
            elif sk == "slice":
                out_shape_list.append(len(sobj))
            elif sk == "none":
                out_shape_list.append(1)

        # Fixed integer axis base offset
        fixed_base = sum(src_st[sdim] * obj for kd, obj, sdim in norm_keys if kd == "int")
        b_n = _numel(bshape)

        # Build flat offsets by iterating over slots
        offsets = [fixed_base]
        # Precompute fancy base contribution per fancy flat index
        fancy_offsets = [0] * b_n
        for pos, bf in bf_map.items():
            sdim = norm_keys[pos][2]
            dim_size = self._shape[sdim]
            st = src_st[sdim]
            fdata = bf._data
            for fi in range(b_n):
                iv = int(fdata[fi])
                if iv < 0:
                    iv += dim_size
                if iv < 0 or iv >= dim_size:
                    raise IndexError(f"Fancy index {fdata[fi]} out of bounds for axis {sdim} with size {dim_size}")
                fancy_offsets[fi] += iv * st

        for sk, sobj, sdim in slots:
            if sk == "fancy_all":
                offsets = [o + fo for o in offsets for fo in fancy_offsets]
            elif sk == "slice":
                st = src_st[sdim]
                offsets = [o + st * v for o in offsets for v in sobj]
            elif sk == "none":
                pass

        return offsets, tuple(out_shape_list), False

    def __getitem__(self, key: Any) -> Any:
        flat_ids, out_shape, is_scalar = self._parse_index(key)
        if is_scalar:
            return self._data[flat_ids[0]]
        return SynArray([self._data[i] for i in flat_ids], out_shape, self._dtype)

    def __setitem__(self, key: Any, value: Any) -> None:
        flat_ids, out_shape, is_scalar = self._parse_index(key)
        cast_fn = self._dtype.cast_scalar
        if is_scalar:
            v = value.item() if isinstance(value, SynArray) else value
            self._data[flat_ids[0]] = cast_fn(v)
            return
        if isinstance(value, (int, float, bool, complex)):
            cv = cast_fn(value)
            for idx in flat_ids:
                self._data[idx] = cv
            return
        val_arr = asarray(value)
        if val_arr.shape != out_shape:
            val_arr = broadcast_to(val_arr, out_shape)
        vdata = val_arr._data
        for idx, v in zip(flat_ids, vdata):
            self._data[idx] = cast_fn(v)

    # ------------------------------------------------------------------
    # Binary / Unary / Matmul Operators
    # ------------------------------------------------------------------
    def _binop(self, other: Any, fn, out_dtype: Optional[SynDType] = None, reverse: bool = False) -> "SynArray":
        o = other if isinstance(other, SynArray) else asarray(other)
        a, b = (o, self) if reverse else (self, o)
        dt = out_dtype if out_dtype is not None else result_type(a.dtype, b.dtype)
        # Fast same-shape or scalar path
        if a._shape == b._shape:
            cast = dt.cast_scalar
            return SynArray([cast(fn(x, y)) for x, y in zip(a._data, b._data)], a._shape, dt)
        if b.size == 1:
            bv = b._data[0]
            cast = dt.cast_scalar
            out_sh = broadcast_shapes(a._shape, b._shape)
            return SynArray([cast(fn(x, bv)) for x in a._data], out_sh, dt) if a._shape == out_sh else _bcast_binop(a, b, fn, dt)
        if a.size == 1:
            av = a._data[0]
            cast = dt.cast_scalar
            out_sh = broadcast_shapes(a._shape, b._shape)
            return SynArray([cast(fn(av, y)) for y in b._data], out_sh, dt) if b._shape == out_sh else _bcast_binop(a, b, fn, dt)
        return _bcast_binop(a, b, fn, dt)

    def __add__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x + y)

    def __radd__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x + y, reverse=True)

    def __sub__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x - y)

    def __rsub__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x - y, reverse=True)

    def __mul__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x * y)

    def __rmul__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x * y, reverse=True)

    def __truediv__(self, o: Any) -> "SynArray":
        od = o.dtype if isinstance(o, SynArray) else asarray(o).dtype
        rt = result_type(self._dtype, od)
        if rt.kind not in ("f", "c"):
            rt = float64
        return self._binop(o, _safe_div, out_dtype=rt)

    def __rtruediv__(self, o: Any) -> "SynArray":
        od = o.dtype if isinstance(o, SynArray) else asarray(o).dtype
        rt = result_type(self._dtype, od)
        if rt.kind not in ("f", "c"):
            rt = float64
        return self._binop(o, _safe_div, out_dtype=rt, reverse=True)

    def __floordiv__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x // y if y != 0 else 0)

    def __rfloordiv__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x // y if y != 0 else 0, reverse=True)

    def __mod__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x % y if y != 0 else 0)

    def __rmod__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x % y if y != 0 else 0, reverse=True)

    def __pow__(self, o: Any) -> "SynArray":
        return self._binop(o, _safe_pow)

    def __rpow__(self, o: Any) -> "SynArray":
        return self._binop(o, _safe_pow, reverse=True)

    def __matmul__(self, o: Any) -> "SynArray":
        return matmul(self, o)

    def __rmatmul__(self, o: Any) -> "SynArray":
        return matmul(o, self)

    def __neg__(self) -> "SynArray":
        return SynArray([-v for v in self._data], self._shape, self._dtype)

    def __pos__(self) -> "SynArray":
        return self.copy()

    def __abs__(self) -> "SynArray":
        dt = (float32 if self._dtype == complex64 else float64) if self._dtype.kind == "c" else self._dtype
        return SynArray([abs(v) for v in self._data], self._shape, dt)

    def __invert__(self) -> "SynArray":
        if self._dtype == bool_:
            return SynArray([not v for v in self._data], self._shape, bool_)
        cast = self._dtype.cast_scalar
        return SynArray([cast(~int(v)) for v in self._data], self._shape, self._dtype)

    def __and__(self, o: Any) -> "SynArray":
        if self._dtype == bool_:
            return self._binop(o, lambda x, y: bool(x) and bool(y), out_dtype=bool_)
        return self._binop(o, lambda x, y: int(x) & int(y))

    def __rand__(self, o: Any) -> "SynArray":
        return self.__and__(o)

    def __or__(self, o: Any) -> "SynArray":
        if self._dtype == bool_:
            return self._binop(o, lambda x, y: bool(x) or bool(y), out_dtype=bool_)
        return self._binop(o, lambda x, y: int(x) | int(y))

    def __ror__(self, o: Any) -> "SynArray":
        return self.__or__(o)

    def __xor__(self, o: Any) -> "SynArray":
        if self._dtype == bool_:
            return self._binop(o, lambda x, y: bool(x) ^ bool(y), out_dtype=bool_)
        return self._binop(o, lambda x, y: int(x) ^ int(y))

    def __rxor__(self, o: Any) -> "SynArray":
        return self.__xor__(o)

    def __lshift__(self, o: Any) -> "SynArray":
        out_dt = self._dtype if isinstance(o, int) else None
        return self._binop(o, lambda x, y: int(x) << int(y), out_dtype=out_dt)

    def __rshift__(self, o: Any) -> "SynArray":
        out_dt = self._dtype if isinstance(o, int) else None
        return self._binop(o, lambda x, y: int(x) >> int(y), out_dtype=out_dt)

    def __eq__(self, o: Any) -> Any:  # type: ignore[override]
        if o is None or o is Ellipsis or isinstance(o, (slice, str, type)):
            return False
        return self._binop(o, lambda x, y: x == y, out_dtype=bool_)

    def __ne__(self, o: Any) -> Any:  # type: ignore[override]
        if o is None or o is Ellipsis or isinstance(o, (slice, str, type)):
            return True
        return self._binop(o, lambda x, y: x != y, out_dtype=bool_)

    def __lt__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x < y, out_dtype=bool_)

    def __le__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x <= y, out_dtype=bool_)

    def __gt__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x > y, out_dtype=bool_)

    def __ge__(self, o: Any) -> "SynArray":
        return self._binop(o, lambda x, y: x >= y, out_dtype=bool_)

    def __iadd__(self, o: Any) -> "SynArray":
        r = self + o
        self._data[:] = [self._dtype.cast_scalar(v) for v in r._data]
        return self

    def __isub__(self, o: Any) -> "SynArray":
        r = self - o
        self._data[:] = [self._dtype.cast_scalar(v) for v in r._data]
        return self

    def __imul__(self, o: Any) -> "SynArray":
        r = self * o
        self._data[:] = [self._dtype.cast_scalar(v) for v in r._data]
        return self

    def __itruediv__(self, o: Any) -> "SynArray":
        r = self / o
        self._data[:] = [self._dtype.cast_scalar(v) for v in r._data]
        return self

    # Reduction convenience methods (delegated to ops)
    def sum(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.sum(self, axis=axis, keepdims=keepdims)

    def mean(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.mean(self, axis=axis, keepdims=keepdims)

    def max(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.max(self, axis=axis, keepdims=keepdims)

    def min(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.min(self, axis=axis, keepdims=keepdims)

    def prod(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.prod(self, axis=axis, keepdims=keepdims)

    def var(self, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.var(self, axis=axis, ddof=ddof, keepdims=keepdims)

    def std(self, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.std(self, axis=axis, ddof=ddof, keepdims=keepdims)

    def any(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.any(self, axis=axis, keepdims=keepdims)

    def all(self, axis: Any = None, keepdims: bool = False) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.all(self, axis=axis, keepdims=keepdims)

    def argmax(self, axis: Any = None) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.argmax(self, axis=axis)

    def argmin(self, axis: Any = None) -> Any:
        from synop.l3_tensor_math._nd import ops
        return ops.argmin(self, axis=axis)

    def clip(self, a_min: Any = None, a_max: Any = None) -> "SynArray":
        from synop.l3_tensor_math._nd import ops
        return ops.clip(self, a_min, a_max)

    def round(self, decimals: int = 0) -> "SynArray":
        from synop.l3_tensor_math._nd import ops
        return ops.round(self, decimals=decimals)


ndarray = SynArray


def _bcast_binop(a: SynArray, b: SynArray, fn, dt: SynDType) -> SynArray:
    out_sh = broadcast_shapes(a._shape, b._shape)
    n = _numel(out_sh)
    if n == 0:
        return SynArray([], out_sh, dt)
    ast = _bcast_strides(a._shape, out_sh)
    bst = _bcast_strides(b._shape, out_sh)
    ad, bd = a._data, b._data
    cast = dt.cast_scalar
    out = [None] * n
    for idx in range(n):
        coords = _unravel(idx, out_sh)
        ia = _ravel(coords, ast)
        ib = _ravel(coords, bst)
        out[idx] = cast(fn(ad[ia], bd[ib]))
    return SynArray(out, out_sh, dt)


# ---------------------------------------------------------------------------
# 4. Creation & External Zero-NumPy Ingestion
# ---------------------------------------------------------------------------

def _infer_nested(obj: Any) -> Tuple[List[Any], Tuple[int, ...], SynDType]:
    if isinstance(obj, SynArray):
        return list(obj._data), obj._shape, obj._dtype
    if isinstance(obj, (list, tuple)):
        if len(obj) == 0:
            return [], (0,), float64
        subs = [_infer_nested(x) for x in obj]
        sub_shape = subs[0][1]
        flat: List[Any] = []
        dts: List[SynDType] = []
        for d, sh, dt in subs:
            flat.extend(d)
            dts.append(dt)
        dt = result_type(*dts)
        if dt != dts[0] or any(x != dt for x in dts):
            cast = dt.cast_scalar
            flat = [cast(v) for v in flat]
        return flat, (len(obj),) + sub_shape, dt
    if isinstance(obj, bool):
        return [obj], (), bool_
    if isinstance(obj, int):
        return [obj], (), int64
    if isinstance(obj, float):
        return [obj], (), float64
    if isinstance(obj, complex):
        return [obj], (), complex128
    # Fallback for external scalars (e.g. numpy scalar)
    if hasattr(obj, "item"):
        return _infer_nested(obj.item())
    return [float(obj)], (), float64


def asarray(x: Any, dtype: Any = None) -> SynArray:
    target = globals()["dtype"](dtype) if dtype is not None else None
    if isinstance(x, SynArray):
        return x.astype(target, copy=False) if target is not None else x
    if isinstance(x, _core.Tensor):
        arr = SynArray.from_synop_tensor(x)
        return arr.astype(target, copy=False) if target is not None else arr
    # Zero-NumPy external array ingestion (np.ndarray, torch.Tensor, memoryview, etc.)
    if hasattr(x, "__array_interface__"):
        iface = x.__array_interface__
        sh = tuple(int(s) for s in iface["shape"])
        dt_in = globals()["dtype"](iface["typestr"])
        if hasattr(x, "tobytes") and iface.get("strides") is None:
            vals = _unpack_bytes(x.tobytes(), dt_in, _numel(sh))
            arr = SynArray(vals, sh, dt_in)
        else:
            flat, sh2, _ = _infer_nested(x.tolist())
            arr = SynArray([dt_in.cast_scalar(v) for v in flat], sh2, dt_in)
        return arr.astype(target, copy=False) if target is not None else arr
    if hasattr(x, "__dlpack__"):
        t = _core.from_dlpack(x)
        arr = SynArray.from_synop_tensor(t)
        return arr.astype(target, copy=False) if target is not None else arr
    flat, sh, dt_in = _infer_nested(x)
    if target is not None and target != dt_in:
        cast = target.cast_scalar
        flat = [cast(v) for v in flat]
        dt_in = target
    return SynArray(flat, sh, dt_in)


def array(x: Any, dtype: Any = None, copy: bool = True) -> SynArray:
    arr = asarray(x, dtype=dtype)
    return arr.copy() if copy else arr


def ascontiguousarray(x: Any, dtype: Any = None) -> SynArray:
    return asarray(x, dtype=dtype)


def _norm_shape(shape: Any) -> Tuple[int, ...]:
    if isinstance(shape, int):
        return (int(shape),)
    return tuple(int(s) for s in shape)


def zeros(shape: Any, dtype: Any = float64) -> SynArray:
    sh = _norm_shape(shape)
    dt = globals()["dtype"](dtype)
    z = dt.cast_scalar(0)
    return SynArray([z] * _numel(sh), sh, dt)


def ones(shape: Any, dtype: Any = float64) -> SynArray:
    sh = _norm_shape(shape)
    dt = globals()["dtype"](dtype)
    o = dt.cast_scalar(1)
    return SynArray([o] * _numel(sh), sh, dt)


def empty(shape: Any, dtype: Any = float64) -> SynArray:
    return zeros(shape, dtype=dtype)


def full(shape: Any, fill_value: Any, dtype: Any = None) -> SynArray:
    sh = _norm_shape(shape)
    dt = globals()["dtype"](dtype) if dtype is not None else _infer_nested(fill_value)[2]
    v = dt.cast_scalar(fill_value)
    return SynArray([v] * _numel(sh), sh, dt)


def zeros_like(a: Any, dtype: Any = None) -> SynArray:
    arr = asarray(a)
    return zeros(arr.shape, dtype=arr.dtype if dtype is None else dtype)


def ones_like(a: Any, dtype: Any = None) -> SynArray:
    arr = asarray(a)
    return ones(arr.shape, dtype=arr.dtype if dtype is None else dtype)


def empty_like(a: Any, dtype: Any = None) -> SynArray:
    return zeros_like(a, dtype=dtype)


def full_like(a: Any, fill_value: Any, dtype: Any = None) -> SynArray:
    arr = asarray(a)
    return full(arr.shape, fill_value, dtype=arr.dtype if dtype is None else dtype)


def eye(N: int, M: Optional[int] = None, k: int = 0, dtype: Any = float64) -> SynArray:
    n = int(N)
    m = n if M is None else int(M)
    dt = globals()["dtype"](dtype)
    z, o = dt.cast_scalar(0), dt.cast_scalar(1)
    data = [z] * (n * m)
    for i in range(n):
        j = i + int(k)
        if 0 <= j < m:
            data[i * m + j] = o
    return SynArray(data, (n, m), dt)


def arange(start: Any, stop: Any = None, step: Any = 1, dtype: Any = None) -> SynArray:
    if stop is None:
        start, stop = 0, start
    if dtype is None:
        if any(isinstance(v, float) for v in (start, stop, step)):
            dt = float64
        else:
            dt = int64
    else:
        dt = globals()["dtype"](dtype)
    vals: List[Any] = []
    cast = dt.cast_scalar
    if step == 0:
        raise ValueError("arange step cannot be zero")
    if dt.kind in ("i", "u"):
        vals = [cast(v) for v in range(int(start), int(stop), int(step))]
    else:
        n = max(0, int(math.ceil((float(stop) - float(start)) / float(step))))
        vals = [cast(float(start) + i * float(step)) for i in range(n)]
    return SynArray(vals, (len(vals),), dt)


def linspace(start: float, stop: float, num: int = 50, endpoint: bool = True, dtype: Any = float64) -> SynArray:
    n = int(num)
    dt = globals()["dtype"](dtype)
    cast = dt.cast_scalar
    if n <= 0:
        return SynArray([], (0,), dt)
    if n == 1:
        return SynArray([cast(float(start))], (1,), dt)
    denom = (n - 1) if endpoint else n
    step = (float(stop) - float(start)) / denom
    vals = [cast(float(start) + i * step) for i in range(n)]
    if endpoint:
        vals[-1] = cast(float(stop))
    return SynArray(vals, (n,), dt)


def logspace(start: float, stop: float, num: int = 50, endpoint: bool = True, base: float = 10.0, dtype: Any = float64) -> SynArray:
    lin = linspace(start, stop, num=num, endpoint=endpoint, dtype=float64)
    dt = globals()["dtype"](dtype)
    cast = dt.cast_scalar
    b = float(base)
    return SynArray([cast(b ** v) for v in lin._data], lin.shape, dt)


def frombuffer(buf: bytes | bytearray | memoryview, dtype: Any = float64, count: int = -1, offset: int = 0) -> SynArray:
    dt = globals()["dtype"](dtype)
    raw = bytes(buf[offset:]) if offset else bytes(buf)
    vals = _unpack_bytes(raw, dt, count)
    return SynArray(vals, (len(vals),), dt)


def broadcast_to(a: Any, shape: Tuple[int, ...]) -> SynArray:
    arr = asarray(a)
    sh = _norm_shape(shape)
    if arr._shape == sh:
        return arr.copy()
    n = _numel(sh)
    if n == 0:
        return SynArray([], sh, arr._dtype)
    bst = _bcast_strides(arr._shape, sh)
    ad = arr._data
    out = [ad[_ravel(_unravel(i, sh), bst)] for i in range(n)]
    return SynArray(out, sh, arr._dtype)


def broadcast_arrays(*args: Any) -> List[SynArray]:
    arrs = [asarray(a) for a in args]
    sh = broadcast_shapes(*(a.shape for a in arrs))
    return [broadcast_to(a, sh) for a in arrs]


def matmul(a: Any, b: Any) -> SynArray:
    """Matrix multiply dispatching 2D f32 blocks to Rust `_core.compute.matmul` when large."""
    aa = asarray(a)
    bb = asarray(b)
    dt = result_type(aa.dtype, bb.dtype)
    a1d = aa.ndim == 1
    b1d = bb.ndim == 1
    if a1d:
        aa = aa.reshape(1, aa.shape[0])
    if b1d:
        bb = bb.reshape(bb.shape[0], 1)
    m, k = aa.shape[-2], aa.shape[-1]
    k2, n = bb.shape[-2], bb.shape[-1]
    if k != k2:
        raise ValueError(f"matmul shape mismatch: {aa.shape} @ {bb.shape}")
    bshape = broadcast_shapes(aa.shape[:-2], bb.shape[:-2])
    aa_b = broadcast_to(aa, bshape + (m, k))
    bb_b = broadcast_to(bb, bshape + (k, n))
    batch = _numel(bshape)
    out_data: List[Any] = []
    # Fast Rust matmul for pure 2D f32
    use_rust = (dt == float32 and m * k * n >= 256)
    ad, bd = aa_b._data, bb_b._data
    cast = dt.cast_scalar
    for bi in range(batch):
        a_off = bi * m * k
        b_off = bi * k * n
        if use_rust:
            ta = _core.Tensor.from_list(ad[a_off : a_off + m * k], [m, k])
            tb = _core.Tensor.from_list(bd[b_off : b_off + k * n], [k, n])
            tc = _core.compute.matmul(ta, tb)
            out_data.extend(tc.tolist())
        else:
            zero = cast(0)
            # Transpose B slice for cache locality
            b_cols = [[bd[b_off + kk * n + j] for kk in range(k)] for j in range(n)]
            for i in range(m):
                a_row = ad[a_off + i * k : a_off + (i + 1) * k]
                for j in range(n):
                    acc = zero
                    bc = b_cols[j]
                    for kk in range(k):
                        acc += a_row[kk] * bc[kk]
                    out_data.append(cast(acc))
    out_shape = list(bshape)
    if not a1d:
        out_shape.append(m)
    if not b1d:
        out_shape.append(n)
    return SynArray(out_data, tuple(out_shape), dt)
