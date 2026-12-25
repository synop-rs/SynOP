"""SynOP Native N-D Array Operations (`synop._nd.ops`) — 100% NumPy-free."""

from __future__ import annotations

import builtins
import cmath
import math
from typing import Any, Callable, List, Optional, Sequence, Tuple, Union

from synop import _core
from synop.l3_tensor_math._nd.core import (
    SynArray,
    SynDType,
    _bcast_strides,
    _numel,
    _ravel,
    _safe_pow,
    _strides,
    _unravel,
    arange,
    array,
    asarray,
    bool_,
    broadcast_shapes,
    broadcast_to,
    complex64,
    complex128,
    dtype,
    empty,
    float16,
    float32,
    float64,
    full,
    inf,
    int64,
    matmul,
    nan,
    ones,
    pi,
    result_type,
    zeros,
)


# ---------------------------------------------------------------------------
# 1. Scalar & Elementwise Math
# ---------------------------------------------------------------------------

def _unary(x: Any, fn: Callable[[Any], Any], force_float: bool = False, out_dt: Optional[SynDType] = None) -> Any:
    is_sc = not isinstance(x, SynArray) and isscalar(x)
    arr = asarray(x)
    if out_dt is not None:
        dt = out_dt
    elif force_float and arr.dtype.kind not in ("f", "c"):
        dt = float64
    else:
        dt = arr.dtype
    cast = dt.cast_scalar
    res = SynArray([cast(fn(v)) for v in arr._data], arr._shape, dt)
    return res.item() if is_sc else res


def _binary(x: Any, y: Any, fn: Callable[[Any, Any], Any], force_float: bool = False, out_dt: Optional[SynDType] = None) -> Any:
    both_sc = not isinstance(x, SynArray) and not isinstance(y, SynArray) and isscalar(x) and isscalar(y)
    a, b = asarray(x), asarray(y)
    if out_dt is not None:
        dt = out_dt
    else:
        dt = result_type(a.dtype, b.dtype)
        if force_float and dt.kind not in ("f", "c"):
            dt = float64
    res = a._binop(b, fn, out_dtype=dt)
    return res.item() if both_sc else res


def isscalar(x: Any) -> bool:
    return isinstance(x, (int, float, bool, complex, str, bytes))


def size(a: Any) -> int:
    return asarray(a).size


def ndim(a: Any) -> int:
    return asarray(a).ndim


def abs(x: Any) -> Any:
    arr = asarray(x)
    dt = (float32 if arr.dtype == complex64 else float64) if arr.dtype.kind == "c" else arr.dtype
    return _unary(x, builtins.abs, out_dt=dt)


def _exp_v(v: Any) -> Any:
    if isinstance(v, complex):
        return cmath.exp(v)
    fv = float(v)
    if fv > 709.78:
        return math.inf
    if fv < -745.13:
        return 0.0
    return math.exp(fv)


def _rust_unary_f32(x: Any, method: str) -> Optional[SynArray]:
    """Delegates f32 unary ops directly to Rust `_core.Tensor.<method>()` when beneficial."""
    if isinstance(x, SynArray) and x.dtype == float32 and x.size >= 32 and x.ndim >= 1:
        t = x.to_synop_tensor()
        return SynArray.from_synop_tensor(getattr(t, method)())
    return None


def exp(x: Any) -> Any:
    r = _rust_unary_f32(x, "exp")
    return r if r is not None else _unary(x, _exp_v, force_float=True)


def _log_v(v: Any) -> Any:
    if isinstance(v, complex):
        return cmath.log(v)
    fv = float(v)
    if math.isnan(fv) or fv < 0.0:
        return math.nan
    if fv == 0.0:
        return -math.inf
    return math.log(fv)


def log(x: Any) -> Any:
    r = _rust_unary_f32(x, "log")
    return r if r is not None else _unary(x, _log_v, force_float=True)


def _log1p_v(v: Any) -> Any:
    if isinstance(v, complex):
        return cmath.log(1.0 + v)
    fv = float(v)
    if math.isnan(fv) or fv < -1.0:
        return math.nan
    if fv == -1.0:
        return -math.inf
    return math.log1p(fv)


def log1p(x: Any) -> Any:
    return _unary(x, _log1p_v, force_float=True)


def _logaddexp_v(a: Any, b: Any) -> float:
    fa, fb = float(a), float(b)
    if math.isnan(fa) or math.isnan(fb):
        return math.nan
    if fa == fb and math.isinf(fa):
        return fa
    m = builtins.max(fa, fb)
    d = builtins.abs(fa - fb)
    return m + math.log1p(math.exp(-d))


def logaddexp(x: Any, y: Any) -> Any:
    return _binary(x, y, _logaddexp_v, force_float=True)


def _sqrt_v(v: Any) -> Any:
    if isinstance(v, complex):
        return cmath.sqrt(v)
    fv = float(v)
    if math.isnan(fv) or fv < 0.0:
        return math.nan
    return math.sqrt(fv)


def sqrt(x: Any) -> Any:
    r = _rust_unary_f32(x, "sqrt")
    return r if r is not None else _unary(x, _sqrt_v, force_float=True)


def power(x: Any, y: Any) -> Any:
    return _binary(x, y, _safe_pow)


def sin(x: Any) -> Any:
    r = _rust_unary_f32(x, "sin")
    return r if r is not None else _unary(x, lambda v: cmath.sin(v) if isinstance(v, complex) else math.sin(float(v)), force_float=True)


def cos(x: Any) -> Any:
    r = _rust_unary_f32(x, "cos")
    return r if r is not None else _unary(x, lambda v: cmath.cos(v) if isinstance(v, complex) else math.cos(float(v)), force_float=True)


def tanh(x: Any) -> Any:
    r = _rust_unary_f32(x, "tanh")
    return r if r is not None else _unary(x, lambda v: cmath.tanh(v) if isinstance(v, complex) else math.tanh(float(v)), force_float=True)


def arctan2(y: Any, x: Any) -> Any:
    return _binary(y, x, lambda a, b: math.atan2(float(a), float(b)), force_float=True)


def sign(x: Any) -> Any:
    def _s(v: Any) -> Any:
        if isinstance(v, float) and math.isnan(v):
            return math.nan
        return 1 if v > 0 else (-1 if v < 0 else 0)
    return _unary(x, _s)


def floor(x: Any) -> Any:
    return _unary(x, lambda v: float(math.floor(v)) if math.isfinite(float(v)) else float(v), force_float=True)


def ceil(x: Any) -> Any:
    return _unary(x, lambda v: float(math.ceil(v)) if math.isfinite(float(v)) else float(v), force_float=True)


def round(x: Any, decimals: int = 0) -> Any:
    d = int(decimals)
    return _unary(x, lambda v: builtins.round(float(v), d) if math.isfinite(float(v)) else float(v))


def maximum(x: Any, y: Any) -> Any:
    def _mx(a: Any, b: Any) -> Any:
        if (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
            return math.nan
        return a if a >= b else b
    return _binary(x, y, _mx)


def minimum(x: Any, y: Any) -> Any:
    def _mn(a: Any, b: Any) -> Any:
        if (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
            return math.nan
        return a if a <= b else b
    return _binary(x, y, _mn)


def clip(a: Any, a_min: Any = None, a_max: Any = None) -> SynArray:
    res = asarray(a).copy()
    if a_min is not None:
        res = maximum(res, a_min)
    if a_max is not None:
        res = minimum(res, a_max)
    return res


def _is_nan(v: Any) -> bool:
    if isinstance(v, complex):
        return math.isnan(v.real) or math.isnan(v.imag)
    return isinstance(v, float) and math.isnan(v)


def _is_inf(v: Any) -> bool:
    if isinstance(v, complex):
        return math.isinf(v.real) or math.isinf(v.imag)
    return isinstance(v, float) and math.isinf(v)


def _is_fin(v: Any) -> bool:
    if isinstance(v, complex):
        return math.isfinite(v.real) and math.isfinite(v.imag)
    return (not isinstance(v, float)) or math.isfinite(v)


def isnan(x: Any) -> Any:
    return _unary(x, _is_nan, out_dt=bool_)


def isinf(x: Any) -> Any:
    return _unary(x, _is_inf, out_dt=bool_)


def isposinf(x: Any) -> Any:
    return _unary(x, lambda v: isinstance(v, float) and math.isinf(v) and v > 0, out_dt=bool_)


def isneginf(x: Any) -> Any:
    return _unary(x, lambda v: isinstance(v, float) and math.isinf(v) and v < 0, out_dt=bool_)


def isfinite(x: Any) -> Any:
    return _unary(x, _is_fin, out_dt=bool_)


def nan_to_num(x: Any, nan: float = 0.0, posinf: Optional[float] = None, neginf: Optional[float] = None) -> SynArray:
    arr = asarray(x)
    from synop.l3_tensor_math._nd.core import finfo
    fi = finfo(arr.dtype if arr.dtype.kind == "f" else float64)
    pinf = fi.max if posinf is None else float(posinf)
    ninf = fi.min if neginf is None else float(neginf)
    nv = float(nan)
    cast = arr.dtype.cast_scalar
    out = []
    for v in arr._data:
        if isinstance(v, float):
            if math.isnan(v):
                out.append(cast(nv))
            elif math.isinf(v):
                out.append(cast(pinf if v > 0 else ninf))
            else:
                out.append(v)
        else:
            out.append(v)
    return SynArray(out, arr._shape, arr._dtype)


def frexp(x: Any) -> Tuple[SynArray, SynArray]:
    arr = asarray(x)
    dt = arr.dtype if arr.dtype.kind == "f" else float64
    ms, es = [], []
    for v in arr._data:
        fv = float(v)
        if not math.isfinite(fv):
            ms.append(dt.cast_scalar(fv))
            es.append(0)
        else:
            m, e = math.frexp(fv)
            ms.append(dt.cast_scalar(m))
            es.append(int(e))
    return SynArray(ms, arr._shape, dt), SynArray(es, arr._shape, int64)


def ldexp(x1: Any, x2: Any) -> SynArray:
    def _ld(a: Any, b: Any) -> float:
        fa = float(a)
        if not math.isfinite(fa):
            return fa
        try:
            return math.ldexp(fa, int(b))
        except OverflowError:
            return math.copysign(math.inf, fa)
    a, b = asarray(x1), asarray(x2)
    dt = a.dtype if a.dtype.kind == "f" else float64
    return a._binop(b, _ld, out_dtype=dt)


def bitwise_and(x: Any, y: Any) -> Any:
    return asarray(x) & asarray(y)


def bitwise_or(x: Any, y: Any) -> Any:
    return asarray(x) | asarray(y)


def bitwise_xor(x: Any, y: Any) -> Any:
    return asarray(x) ^ asarray(y)


def bitwise_not(x: Any) -> Any:
    return ~asarray(x)


def left_shift(x: Any, y: Any) -> Any:
    return asarray(x) << asarray(y)


def right_shift(x: Any, y: Any) -> Any:
    return asarray(x) >> asarray(y)


def _bessel_i0(x: float) -> float:
    ax = builtins.abs(x)
    if ax < 3.75:
        t = (x / 3.75) ** 2
        return 1.0 + t * (3.5156229 + t * (3.0899424 + t * (1.2067492 + t * (0.2659732 + t * (0.0360768 + t * 0.0045813)))))
    t = 3.75 / ax
    return (math.exp(ax) / math.sqrt(ax)) * (
        0.39894228 + t * (0.01328592 + t * (0.00225319 + t * (-0.00157565 + t * (0.00916281 + t * (-0.02057706 + t * (0.02635537 + t * (-0.01647633 + t * 0.00392377)))))))
    )


def kaiser(M: int, beta: float) -> SynArray:
    m = int(M)
    if m <= 0:
        return SynArray([], (0,), float64)
    if m == 1:
        return SynArray([1.0], (1,), float64)
    alpha = (m - 1) / 2.0
    denom = _bessel_i0(float(beta))
    vals = []
    for n in range(m):
        r = (n - alpha) / alpha
        arg = float(beta) * math.sqrt(builtins.max(0.0, 1.0 - r * r))
        vals.append(_bessel_i0(arg) / denom)
    return SynArray(vals, (m,), float64)


class vectorize:
    def __init__(self, pyfunc: Callable[..., Any], otypes: Optional[Sequence[Any]] = None) -> None:
        self.pyfunc = pyfunc
        self.otypes = list(otypes) if otypes is not None else None

    def __call__(self, *args: Any) -> SynArray:
        arrs = [asarray(a) for a in args]
        sh = broadcast_shapes(*(a.shape for a in arrs))
        b_arrs = [broadcast_to(a, sh) for a in arrs]
        n = _numel(sh)
        out = [self.pyfunc(*(ba._data[i] for ba in b_arrs)) for i in range(n)]
        dt = dtype(self.otypes[0]) if self.otypes else (asarray(out[0]).dtype if out else float64)
        return SynArray([dt.cast_scalar(v) for v in out], sh, dt)


class _AddUfunc:
    def __call__(self, a: Any, b: Any) -> SynArray:
        return asarray(a) + asarray(b)

    def at(self, a: SynArray, indices: Any, b: Any) -> None:
        """Unbuffered in-place scatter addition."""
        b_arr = asarray(b)
        if not isinstance(indices, tuple):
            indices = (indices,)
        idx_arrs = [asarray(ix, dtype=int64) for ix in indices]
        bshape = broadcast_shapes(*(ia.shape for ia in idx_arrs))
        b_idx = [broadcast_to(ia, bshape) for ia in idx_arrs]
        n = _numel(bshape)
        tail_shape = a.shape[len(idx_arrs) :]
        b_exp = broadcast_to(b_arr, bshape + tail_shape)
        tail_n = _numel(tail_shape)
        ast = _strides(a.shape)
        cast = a.dtype.cast_scalar
        for fi in range(n):
            base = 0
            for d, ia in enumerate(b_idx):
                iv = int(ia._data[fi])
                if iv < 0:
                    iv += a.shape[d]
                base += iv * ast[d]
            for ti in range(tail_n):
                a._data[base + ti] = cast(a._data[base + ti] + b_exp._data[fi * tail_n + ti])


add = _AddUfunc()


# ---------------------------------------------------------------------------
# 2. Where, Comparisons & Indexing Utilities
# ---------------------------------------------------------------------------

def where(condition: Any, x: Any = None, y: Any = None) -> Any:
    cond = asarray(condition, dtype=bool_)
    if x is None and y is None:
        coords_per_dim = [[] for _ in range(cond.ndim)]
        for i, m in enumerate(cond._data):
            if m:
                c = _unravel(i, cond.shape)
                for d in range(cond.ndim):
                    coords_per_dim[d].append(c[d])
        return tuple(SynArray(c, (len(c),), int64) for c in coords_per_dim)
    xa, ya = asarray(x), asarray(y)
    dt = result_type(xa.dtype, ya.dtype)
    sh = broadcast_shapes(cond.shape, xa.shape, ya.shape)
    cb = broadcast_to(cond, sh)
    xb = broadcast_to(xa, sh)
    yb = broadcast_to(ya, sh)
    cast = dt.cast_scalar
    out = [cast(xv if cv else yv) for cv, xv, yv in zip(cb._data, xb._data, yb._data)]
    return SynArray(out, sh, dt)


def flatnonzero(a: Any) -> SynArray:
    arr = asarray(a)
    ids = [i for i, v in enumerate(arr._data) if bool(v)]
    return SynArray(ids, (len(ids),), int64)


def argwhere(a: Any) -> SynArray:
    arr = asarray(a)
    coords: List[int] = []
    cnt = 0
    for i, v in enumerate(arr._data):
        if bool(v):
            coords.extend(_unravel(i, arr.shape))
            cnt += 1
    return SynArray(coords, (cnt, arr.ndim), int64)


def count_nonzero(a: Any, axis: Any = None) -> Any:
    arr = asarray(a)
    b = SynArray([1 if bool(v) else 0 for v in arr._data], arr._shape, int64)
    return sum(b, axis=axis)


def ix_(*args: Any) -> Tuple[SynArray, ...]:
    n = len(args)
    out = []
    for i, seq in enumerate(args):
        a = asarray(seq)
        if a.dtype == bool_:
            a = flatnonzero(a)
        sh = [1] * n
        sh[i] = a.size
        out.append(a.reshape(*sh))
    return tuple(out)


def meshgrid(*xi: Any, indexing: str = "xy") -> List[SynArray]:
    arrs = [asarray(x).ravel() for x in xi]
    ndim_m = len(arrs)
    if ndim_m == 0:
        return []
    if indexing == "xy" and ndim_m >= 2:
        shape = [arrs[1].size, arrs[0].size] + [a.size for a in arrs[2:]]
        outs = []
        for i, a in enumerate(arrs):
            s = [1] * ndim_m
            s[1 if i == 0 else (0 if i == 1 else i)] = a.size
            outs.append(broadcast_to(a.reshape(*s), tuple(shape)))
        return outs
    shape = [a.size for a in arrs]
    outs = []
    for i, a in enumerate(arrs):
        s = [1] * ndim_m
        s[i] = a.size
        outs.append(broadcast_to(a.reshape(*s), tuple(shape)))
    return outs


def triu_indices(n: int, k: int = 0, m: Optional[int] = None) -> Tuple[SynArray, SynArray]:
    rows, cols = int(n), int(n if m is None else m)
    ri, ci = [], []
    for i in range(rows):
        for j in range(builtins.max(0, i + int(k)), cols):
            ri.append(i)
            ci.append(j)
    return SynArray(ri, (len(ri),), int64), SynArray(ci, (len(ci),), int64)


def diag(v: Any, k: int = 0) -> SynArray:
    arr = asarray(v)
    if arr.ndim == 1:
        n = arr.size + builtins.abs(int(k))
        out = zeros((n, n), dtype=arr.dtype)
        for i, val in enumerate(arr._data):
            r = i if k >= 0 else i - k
            c = i + k if k >= 0 else i
            out._data[r * n + c] = val
        return out
    if arr.ndim == 2:
        return diagonal(arr, offset=k)
    raise ValueError("diag requires 1D or 2D array")


def diagonal(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> SynArray:
    arr = asarray(a)
    a1 = axis1 + arr.ndim if axis1 < 0 else axis1
    a2 = axis2 + arr.ndim if axis2 < 0 else axis2
    other = [i for i in range(arr.ndim) if i not in (a1, a2)]
    perm = other + [a1, a2]
    t = arr.transpose(perm)
    r, c = t.shape[-2], t.shape[-1]
    lead = t.shape[:-2]
    off = int(offset)
    coords = []
    for i in range(r):
        j = i + off
        if 0 <= j < c:
            coords.append((i, j))
    dlen = len(coords)
    lead_n = _numel(lead)
    out = []
    for bi in range(lead_n):
        base = bi * r * c
        for i, j in coords:
            out.append(t._data[base + i * c + j])
    return SynArray(out, lead + (dlen,), arr.dtype)


def trace(a: Any, offset: int = 0, axis1: int = 0, axis2: int = 1) -> Any:
    d = diagonal(a, offset=offset, axis1=axis1, axis2=axis2)
    return sum(d, axis=-1)


# ---------------------------------------------------------------------------
# 3. Shape Manipulation, Joining, Splitting & Padding
# ---------------------------------------------------------------------------

def squeeze(a: Any, axis: Any = None) -> SynArray:
    return asarray(a).squeeze(axis=axis)


def expand_dims(a: Any, axis: int) -> SynArray:
    arr = asarray(a)
    ax = axis + arr.ndim + 1 if axis < 0 else axis
    sh = list(arr.shape)
    sh.insert(ax, 1)
    return arr.reshape(*sh)


def swapaxes(a: Any, axis1: int, axis2: int) -> SynArray:
    return asarray(a).swapaxes(axis1, axis2)


def moveaxis(a: Any, source: Union[int, Sequence[int]], destination: Union[int, Sequence[int]]) -> SynArray:
    arr = asarray(a)
    nd = arr.ndim
    src = [source] if isinstance(source, int) else list(source)
    dst = [destination] if isinstance(destination, int) else list(destination)
    src = [s + nd if s < 0 else s for s in src]
    dst = [d + nd if d < 0 else d for d in dst]
    order = [i for i in range(nd) if i not in src]
    for d, s in sorted(zip(dst, src)):
        order.insert(d, s)
    return arr.transpose(order)


def concatenate(arrays: Sequence[Any], axis: int = 0) -> SynArray:
    arrs = [asarray(a) for a in arrays]
    if not arrs:
        raise ValueError("Need at least one array to concatenate")
    dt = result_type(*(a.dtype for a in arrs))
    arrs = [a.astype(dt, copy=False) for a in arrs]
    nd = arrs[0].ndim
    ax = axis + nd if axis < 0 else axis
    outer = _numel(arrs[0].shape[:ax])
    inner = _numel(arrs[0].shape[ax + 1 :])
    cat_dim = builtins.sum(a.shape[ax] for a in arrs)
    out_shape = arrs[0].shape[:ax] + (cat_dim,) + arrs[0].shape[ax + 1 :]
    out: List[Any] = []
    for o in range(outer):
        for a in arrs:
            chunk = a.shape[ax] * inner
            start = o * chunk
            out.extend(a._data[start : start + chunk])
    return SynArray(out, out_shape, dt)


def stack(arrays: Sequence[Any], axis: int = 0) -> SynArray:
    arrs = [expand_dims(asarray(a), axis) for a in arrays]
    return concatenate(arrs, axis=axis)


def vstack(tup: Sequence[Any]) -> SynArray:
    arrs = [asarray(a) for a in tup]
    arrs = [a.reshape(1, a.size) if a.ndim <= 1 else a for a in arrs]
    return concatenate(arrs, axis=0)


def hstack(tup: Sequence[Any]) -> SynArray:
    arrs = [asarray(a) for a in tup]
    if builtins.all(a.ndim == 1 for a in arrs):
        return concatenate(arrs, axis=0)
    arrs = [a.reshape(1) if a.ndim == 0 else a for a in arrs]
    return concatenate(arrs, axis=1)


def dstack(tup: Sequence[Any]) -> SynArray:
    arrs = []
    for x in tup:
        a = asarray(x)
        if a.ndim == 0:
            a = a.reshape(1, 1, 1)
        elif a.ndim == 1:
            a = a.reshape(1, a.size, 1)
        elif a.ndim == 2:
            a = a.reshape(a.shape[0], a.shape[1], 1)
        arrs.append(a)
    return concatenate(arrs, axis=2)


def column_stack(tup: Sequence[Any]) -> SynArray:
    arrs = []
    for x in tup:
        a = asarray(x)
        if a.ndim < 2:
            a = a.reshape(a.size, 1)
        arrs.append(a)
    return concatenate(arrs, axis=1)


def split(ary: Any, indices_or_sections: Any, axis: int = 0) -> List[SynArray]:
    arr = asarray(ary)
    ax = axis + arr.ndim if axis < 0 else axis
    n = arr.shape[ax]
    if isinstance(indices_or_sections, int):
        k = int(indices_or_sections)
        if n % k != 0:
            raise ValueError("array split does not result in an equal division")
        step = n // k
        bounds = list(range(0, n + 1, step))
    else:
        pts = [int(p) for p in indices_or_sections]
        bounds = [0] + pts + [n]
    res = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        sl = [slice(None)] * arr.ndim
        sl[ax] = slice(s, e)
        res.append(arr[tuple(sl)])
    return res


def repeat(a: Any, repeats: Any, axis: Optional[int] = None) -> SynArray:
    arr = asarray(a)
    if axis is None:
        flat = arr.ravel()
        if isinstance(repeats, int):
            r = int(repeats)
            out = [v for v in flat._data for _ in range(r)]
        else:
            reps = [int(x) for x in asarray(repeats)._data]
            out = [v for v, r in zip(flat._data, reps) for _ in range(r)]
        return SynArray(out, (len(out),), arr.dtype)
    ax = axis + arr.ndim if axis < 0 else axis
    if isinstance(repeats, int):
        reps = [int(repeats)] * arr.shape[ax]
    else:
        reps = [int(x) for x in asarray(repeats)._data]
    idx = [i for i, r in enumerate(reps) for _ in range(r)]
    return take(arr, idx, axis=ax)


def tile(A: Any, reps: Any) -> SynArray:
    arr = asarray(A)
    r = (int(reps),) if isinstance(reps, int) else tuple(int(x) for x in reps)
    if len(r) < arr.ndim:
        r = (1,) * (arr.ndim - len(r)) + r
    elif len(r) > arr.ndim:
        arr = arr.reshape((1,) * (len(r) - arr.ndim) + arr.shape)
    out_sh = tuple(s * rp for s, rp in zip(arr.shape, r))
    n = _numel(out_sh)
    src_st = _strides(arr.shape)
    src_sh = arr.shape
    out = [None] * n
    for i in range(n):
        c = _unravel(i, out_sh)
        sc = tuple(ci % si for ci, si in zip(c, src_sh))
        out[i] = arr._data[_ravel(sc, src_st)]
    return SynArray(out, out_sh, arr.dtype)


def rot90(m: Any, k: int = 1, axes: Tuple[int, int] = (0, 1)) -> SynArray:
    arr = asarray(m)
    kk = int(k) % 4
    a0 = axes[0] + arr.ndim if axes[0] < 0 else axes[0]
    a1 = axes[1] + arr.ndim if axes[1] < 0 else axes[1]
    if kk == 0:
        return arr.copy()
    def _flip_ax(x: SynArray, ax: int) -> SynArray:
        sl = [slice(None)] * x.ndim
        sl[ax] = slice(None, None, -1)
        return x[tuple(sl)]
    if kk == 1:
        return _flip_ax(arr, a1).swapaxes(a0, a1)
    if kk == 2:
        return _flip_ax(_flip_ax(arr, a0), a1)
    return _flip_ax(arr.swapaxes(a0, a1), a1)


def pad(array_in: Any, pad_width: Any, mode: str = "constant", constant_values: Any = 0) -> SynArray:
    arr = asarray(array_in)
    nd = arr.ndim
    if isinstance(pad_width, int):
        pw = [(pad_width, pad_width)] * nd
    elif isinstance(pad_width, (tuple, list)) and len(pad_width) == 2 and isinstance(pad_width[0], int):
        pw = [(int(pad_width[0]), int(pad_width[1]))] * nd
    else:
        pw = [(int(p), int(p)) if isinstance(p, int) else (int(p[0]), int(p[1])) for p in pad_width]
    out_sh = tuple(arr.shape[d] + pw[d][0] + pw[d][1] for d in range(nd))
    n = _numel(out_sh)
    src_st = _strides(arr.shape)
    cval = arr.dtype.cast_scalar(constant_values)
    out = [None] * n
    for idx in range(n):
        coords = _unravel(idx, out_sh)
        src_c = []
        oob = False
        for d, ci in enumerate(coords):
            s = arr.shape[d]
            p0 = pw[d][0]
            j = ci - p0
            if 0 <= j < s:
                src_c.append(j)
            elif mode == "constant":
                oob = True
                break
            elif mode == "edge":
                src_c.append(0 if j < 0 else s - 1)
            elif mode == "reflect":
                if s <= 1:
                    src_c.append(0)
                else:
                    period = 2 * (s - 1)
                    jj = builtins.abs(j) % period
                    src_c.append(jj if jj < s else period - jj)
            elif mode == "wrap":
                src_c.append(j % s if s > 0 else 0)
            else:
                raise ValueError(f"Unsupported pad mode: {mode}")
        out[idx] = cval if oob else arr._data[_ravel(src_c, src_st)]
    return SynArray(out, out_sh, arr.dtype)


# ---------------------------------------------------------------------------
# 4. Reductions, Cumulative Ops, Sorting & Search
# ---------------------------------------------------------------------------

def _reduce_axes(arr: SynArray, axis: Any, keepdims: bool, fn: Callable[[List[Any]], Any], out_dt: SynDType) -> Any:
    if axis is None:
        val = out_dt.cast_scalar(fn(arr._data))
        if keepdims:
            return SynArray([val], (1,) * arr.ndim, out_dt)
        return val
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    norm_axes = sorted({a + arr.ndim if a < 0 else a for a in axes})
    keep_axes = [i for i in range(arr.ndim) if i not in norm_axes]
    perm = keep_axes + norm_axes
    t = arr.transpose(perm) if perm != list(range(arr.ndim)) else arr
    outer_sh = tuple(arr.shape[i] for i in keep_axes)
    inner_n = _numel(tuple(arr.shape[i] for i in norm_axes))
    outer_n = _numel(outer_sh)
    cast = out_dt.cast_scalar
    out_data = [cast(fn(t._data[i * inner_n : (i + 1) * inner_n])) for i in range(outer_n)]
    if keepdims:
        final_sh = tuple(1 if i in norm_axes else arr.shape[i] for i in range(arr.ndim))
        return SynArray(out_data, final_sh, out_dt)
    if not outer_sh:
        return out_data[0]
    return SynArray(out_data, outer_sh, out_dt)


def sum(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    dt = int64 if arr.dtype == bool_ else arr.dtype
    return _reduce_axes(arr, axis, keepdims, lambda xs: builtins.sum(xs, dt.cast_scalar(0)), dt)


def prod(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    dt = int64 if arr.dtype == bool_ else arr.dtype
    def _p(xs: List[Any]) -> Any:
        acc = dt.cast_scalar(1)
        for v in xs:
            acc *= v
        return acc
    return _reduce_axes(arr, axis, keepdims, _p, dt)


def mean(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    dt = arr.dtype if arr.dtype.kind in ("f", "c") else float64
    return _reduce_axes(arr, axis, keepdims, lambda xs: builtins.sum(xs, 0.0) / len(xs) if xs else math.nan, dt)


def max(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    def _mx(xs: List[Any]) -> Any:
        best = xs[0]
        for v in xs[1:]:
            if _is_nan(v):
                return math.nan
            if not _is_nan(best) and v > best:
                best = v
        return best
    return _reduce_axes(arr, axis, keepdims, _mx, arr.dtype)


def min(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    def _mn(xs: List[Any]) -> Any:
        best = xs[0]
        for v in xs[1:]:
            if _is_nan(v):
                return math.nan
            if not _is_nan(best) and v < best:
                best = v
        return best
    return _reduce_axes(arr, axis, keepdims, _mn, arr.dtype)


def var(a: Any, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> Any:
    arr = asarray(a)
    dt = arr.dtype if arr.dtype.kind == "f" else float64
    def _v(xs: List[Any]) -> float:
        n = len(xs)
        if n - ddof <= 0:
            return math.nan
        mu = builtins.sum(float(x) for x in xs) / n
        return builtins.sum((float(x) - mu) ** 2 for x in xs) / (n - ddof)
    return _reduce_axes(arr, axis, keepdims, _v, dt)


def std(a: Any, axis: Any = None, ddof: int = 0, keepdims: bool = False) -> Any:
    v = var(a, axis=axis, ddof=ddof, keepdims=keepdims)
    return sqrt(v)


def all(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    return _reduce_axes(arr, axis, keepdims, lambda xs: builtins.all(bool(x) for x in xs), bool_)


def any(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    return _reduce_axes(arr, axis, keepdims, lambda xs: builtins.any(bool(x) for x in xs), bool_)


def argmax(a: Any, axis: Optional[int] = None) -> Any:
    arr = asarray(a)
    def _am(xs: List[Any]) -> int:
        best_i, best_v = 0, xs[0]
        for i in range(1, len(xs)):
            if xs[i] > best_v:
                best_i, best_v = i, xs[i]
        return best_i
    return _reduce_axes(arr, axis, False, _am, int64)


def argmin(a: Any, axis: Optional[int] = None) -> Any:
    arr = asarray(a)
    def _am(xs: List[Any]) -> int:
        best_i, best_v = 0, xs[0]
        for i in range(1, len(xs)):
            if xs[i] < best_v:
                best_i, best_v = i, xs[i]
        return best_i
    return _reduce_axes(arr, axis, False, _am, int64)


def nansum(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    dt = arr.dtype if arr.dtype.kind in ("f", "c") else float64
    return _reduce_axes(arr, axis, keepdims, lambda xs: builtins.sum((x for x in xs if not _is_nan(x)), dt.cast_scalar(0)), dt)


def nanmean(a: Any, axis: Any = None, keepdims: bool = False) -> Any:
    arr = asarray(a)
    dt = arr.dtype if arr.dtype.kind in ("f", "c") else float64
    def _nm(xs: List[Any]) -> Any:
        valid = [x for x in xs if not _is_nan(x)]
        return builtins.sum(valid, 0.0) / len(valid) if valid else math.nan
    return _reduce_axes(arr, axis, keepdims, _nm, dt)


def cumsum(a: Any, axis: Optional[int] = None) -> SynArray:
    arr = asarray(a)
    if axis is None:
        acc = arr.dtype.cast_scalar(0)
        out = []
        for v in arr._data:
            acc = arr.dtype.cast_scalar(acc + v)
            out.append(acc)
        return SynArray(out, (len(out),), arr.dtype)
    ax = axis + arr.ndim if axis < 0 else axis
    m = moveaxis(arr, ax, -1)
    k = m.shape[-1]
    out = []
    for i in range(m.size // k if k else 0):
        acc = arr.dtype.cast_scalar(0)
        for v in m._data[i * k : (i + 1) * k]:
            acc = arr.dtype.cast_scalar(acc + v)
            out.append(acc)
    return moveaxis(SynArray(out, m.shape, arr.dtype), -1, ax)


def cumprod(a: Any, axis: Optional[int] = None) -> SynArray:
    arr = asarray(a)
    if axis is None:
        acc = arr.dtype.cast_scalar(1)
        out = []
        for v in arr._data:
            acc = arr.dtype.cast_scalar(acc * v)
            out.append(acc)
        return SynArray(out, (len(out),), arr.dtype)
    ax = axis + arr.ndim if axis < 0 else axis
    m = moveaxis(arr, ax, -1)
    k = m.shape[-1]
    out = []
    for i in range(m.size // k if k else 0):
        acc = arr.dtype.cast_scalar(1)
        for v in m._data[i * k : (i + 1) * k]:
            acc = arr.dtype.cast_scalar(acc * v)
            out.append(acc)
    return moveaxis(SynArray(out, m.shape, arr.dtype), -1, ax)


def diff(a: Any, n: int = 1, axis: int = -1, prepend: Any = None, append: Any = None) -> SynArray:
    arr = asarray(a)
    ax = axis + arr.ndim if axis < 0 else axis
    parts = []
    if prepend is not None:
        p = asarray(prepend)
        if p.ndim == 0:
            sh = list(arr.shape)
            sh[ax] = 1
            p = full(tuple(sh), p.item(), dtype=arr.dtype)
        parts.append(p)
    parts.append(arr)
    if append is not None:
        ap = asarray(append)
        if ap.ndim == 0:
            sh = list(arr.shape)
            sh[ax] = 1
            ap = full(tuple(sh), ap.item(), dtype=arr.dtype)
        parts.append(ap)
    cur = concatenate(parts, axis=ax) if len(parts) > 1 else arr
    for _ in range(int(n)):
        s1 = [slice(None)] * cur.ndim
        s2 = [slice(None)] * cur.ndim
        s1[ax] = slice(1, None)
        s2[ax] = slice(None, -1)
        cur = cur[tuple(s1)] - cur[tuple(s2)]
    return cur


def take(a: Any, indices: Any, axis: Optional[int] = None) -> SynArray:
    arr = asarray(a)
    idx = asarray(indices, dtype=int64)
    if axis is None:
        flat = arr._data
        n = len(flat)
        out = [flat[i + n if i < 0 else i] for i in idx._data]
        return SynArray(out, idx.shape, arr.dtype)
    ax = axis + arr.ndim if axis < 0 else axis
    sl = [slice(None)] * arr.ndim
    sl[ax] = idx
    return arr[tuple(sl)]


def take_along_axis(arr: Any, indices: Any, axis: int) -> SynArray:
    a = asarray(arr)
    idx = asarray(indices, dtype=int64)
    ax = axis + a.ndim if axis < 0 else axis
    am = moveaxis(a, ax, -1)
    im = moveaxis(idx, ax, -1)
    ak = am.shape[-1]
    ik = im.shape[-1]
    outer_sh = im.shape[:-1]
    am_b = broadcast_to(am, outer_sh + (ak,))
    outer_n = _numel(outer_sh)
    out = []
    for o in range(outer_n):
        base = o * ak
        ibase = o * ik
        for j in range(ik):
            iv = int(im._data[ibase + j])
            if iv < 0:
                iv += ak
            out.append(am_b._data[base + iv])
    return moveaxis(SynArray(out, outer_sh + (ik,), a.dtype), -1, ax)


def sort(a: Any, axis: int = -1) -> SynArray:
    arr = asarray(a)
    ax = axis + arr.ndim if axis < 0 else axis
    m = moveaxis(arr, ax, -1)
    k = m.shape[-1]
    out = []
    for i in range(m.size // k if k else 0):
        row = list(m._data[i * k : (i + 1) * k])
        row.sort(key=lambda v: (1, 0.0) if _is_nan(v) else (0, v))
        out.extend(row)
    return moveaxis(SynArray(out, m.shape, arr.dtype), -1, ax)


def argsort(a: Any, axis: int = -1, kind: str = "stable") -> SynArray:
    arr = asarray(a)
    ax = axis + arr.ndim if axis < 0 else axis
    m = moveaxis(arr, ax, -1)
    k = m.shape[-1]
    out = []
    for i in range(m.size // k if k else 0):
        row = m._data[i * k : (i + 1) * k]
        order = sorted(range(k), key=lambda j: (1, 0.0) if _is_nan(row[j]) else (0, row[j]))
        out.extend(order)
    return moveaxis(SynArray(out, m.shape, int64), -1, ax)


def searchsorted(a: Any, v: Any, side: str = "left") -> Any:
    import bisect
    arr = asarray(a).ravel()._data
    va = asarray(v)
    fn = bisect.bisect_left if side == "left" else bisect.bisect_right
    out = [fn(arr, x) for x in va._data]
    if isscalar(v):
        return out[0]
    return SynArray(out, va.shape, int64)


def isin(element: Any, test_elements: Any, assume_unique: bool = False, invert: bool = False) -> SynArray:
    el = asarray(element)
    te = set(asarray(test_elements)._data)
    out = [(v not in te) if invert else (v in te) for v in el._data]
    return SynArray(out, el.shape, bool_)


def bincount(x: Any, weights: Any = None, minlength: int = 0) -> SynArray:
    xa = asarray(x, dtype=int64).ravel()
    mx = builtins.max(xa._data) + 1 if xa._data else 0
    n = builtins.max(int(minlength), mx)
    if weights is None:
        counts = [0] * n
        for v in xa._data:
            counts[int(v)] += 1
        return SynArray(counts, (n,), int64)
    wa = asarray(weights, dtype=float64).ravel()
    counts_f = [0.0] * n
    for v, w in zip(xa._data, wa._data):
        counts_f[int(v)] += float(w)
    return SynArray(counts_f, (n,), float64)


def quantile(a: Any, q: Any, axis: Optional[int] = None, keepdims: bool = False, method: str = "linear") -> Any:
    arr = asarray(a, dtype=float64)
    qa = asarray(q, dtype=float64)
    q_scalar = qa.ndim == 0

    def _q1d(xs: List[float], qv: float) -> float:
        s = sorted(xs)
        n = len(s)
        if n == 0:
            return math.nan
        pos = qv * (n - 1)
        lo = int(math.floor(pos))
        hi = int(math.ceil(pos))
        frac = pos - lo
        if method == "lower":
            return s[lo]
        if method == "higher":
            return s[hi]
        if method == "midpoint":
            return 0.5 * (s[lo] + s[hi])
        if method == "nearest":
            return s[builtins.round(pos)]
        return s[lo] * (1.0 - frac) + s[hi] * frac

    if q_scalar:
        qv = float(qa.item())
        return _reduce_axes(arr, axis, keepdims, lambda xs: _q1d(xs, qv), float64)
    parts = [asarray(_reduce_axes(arr, axis, keepdims, lambda xs, qv=float(q_i): _q1d(xs, qv), float64)) for q_i in qa._data]
    return stack(parts, axis=0)


def histogram(a: Any, bins: Any = 10, range: Optional[Tuple[float, float]] = None, weights: Any = None, density: bool = False) -> Tuple[SynArray, SynArray]:
    arr = asarray(a, dtype=float64).ravel()
    data = arr._data
    if isinstance(bins, int):
        nb = int(bins)
        lo, hi = (float(builtins.min(data)), float(builtins.max(data))) if range is None else (float(range[0]), float(range[1]))
        if lo == hi:
            lo -= 0.5
            hi += 0.5
        edges = [lo + i * (hi - lo) / nb for i in builtins.range(nb + 1)]
        edges[-1] = hi
    else:
        edges = [float(e) for e in asarray(bins, dtype=float64).ravel()._data]
        nb = len(edges) - 1
    wdata = [1.0] * len(data) if weights is None else [float(w) for w in asarray(weights, dtype=float64).ravel()._data]
    counts = [0.0] * nb
    for v, w in zip(data, wdata):
        if v < edges[0] or v > edges[-1]:
            continue
        if v == edges[-1]:
            counts[-1] += w
        else:
            # binary search bin
            lo_i, hi_i = 0, nb - 1
            while lo_i <= hi_i:
                mid = (lo_i + hi_i) // 2
                if edges[mid] <= v < edges[mid + 1]:
                    counts[mid] += w
                    break
                elif v < edges[mid]:
                    hi_i = mid - 1
                else:
                    lo_i = mid + 1
    if density:
        total = builtins.sum(counts)
        if total > 0:
            counts = [c / (total * (edges[i + 1] - edges[i])) for i, c in enumerate(counts)]
        return SynArray(counts, (nb,), float64), SynArray(edges, (nb + 1,), float64)
    if weights is None:
        return SynArray([int(c) for c in counts], (nb,), int64), SynArray(edges, (nb + 1,), float64)
    return SynArray(counts, (nb,), float64), SynArray(edges, (nb + 1,), float64)


def cov(m: Any, rowvar: bool = True, bias: bool = False, ddof: Optional[int] = None, fweights: Any = None, aweights: Any = None) -> SynArray:
    x = asarray(m, dtype=float64)
    if x.ndim == 1:
        x = x.reshape(1, x.size)
    if not rowvar and x.shape[0] != 1:
        x = x.T
    n_var, n_obs = x.shape
    if ddof is None:
        ddof = 0 if bias else 1
    if fweights is None and aweights is None:
        means = [builtins.sum(x._data[i * n_obs : (i + 1) * n_obs]) / n_obs for i in range(n_var)]
        xc = [x._data[i * n_obs + j] - means[i] for i in range(n_var) for j in range(n_obs)]
        denom = builtins.max(n_obs - ddof, 0)
        out = []
        for i in range(n_var):
            for j in range(n_var):
                acc = builtins.sum(xc[i * n_obs + k] * xc[j * n_obs + k] for k in range(n_obs))
                out.append(acc / denom if denom > 0 else math.nan)
        return SynArray(out, (n_var, n_var), float64) if n_var > 1 else SynArray(out, (), float64)
    w = [1.0] * n_obs
    if fweights is not None:
        fw = asarray(fweights, dtype=float64).ravel()._data
        w = [wi * fwi for wi, fwi in zip(w, fw)]
    if aweights is not None:
        aw = asarray(aweights, dtype=float64).ravel()._data
        w = [wi * awi for wi, awi in zip(w, aw)]
    w_sum = builtins.sum(w)
    means = [builtins.sum(x._data[i * n_obs + k] * w[k] for k in range(n_obs)) / w_sum for i in range(n_var)]
    if aweights is None:
        fact = w_sum - ddof
    else:
        w2_sum = builtins.sum(w[k] * (asarray(aweights, dtype=float64).ravel()._data[k]) for k in range(n_obs))
        fact = w_sum - ddof * w2_sum / w_sum
    out = []
    for i in range(n_var):
        for j in range(n_var):
            acc = builtins.sum(w[k] * (x._data[i * n_obs + k] - means[i]) * (x._data[j * n_obs + k] - means[j]) for k in range(n_obs))
            out.append(acc / fact if fact != 0 else math.nan)
    return SynArray(out, (n_var, n_var), float64) if n_var > 1 else SynArray(out, (), float64)


def corrcoef(x: Any, rowvar: bool = True) -> SynArray:
    c = cov(x, rowvar=rowvar)
    if c.ndim == 0:
        return SynArray([1.0], (), float64)
    n = c.shape[0]
    d = [math.sqrt(builtins.max(c._data[i * n + i], 0.0)) for i in range(n)]
    out = []
    for i in range(n):
        for j in range(n):
            den = d[i] * d[j]
            out.append(c._data[i * n + j] / den if den > 0 else math.nan)
    return SynArray(out, (n, n), float64)


# ---------------------------------------------------------------------------
# 5. Comparisons
# ---------------------------------------------------------------------------

def isclose(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> SynArray:
    def _ic(x: Any, y: Any) -> bool:
        if _is_nan(x) or _is_nan(y):
            return equal_nan and _is_nan(x) and _is_nan(y)
        if _is_inf(x) or _is_inf(y):
            return x == y
        return builtins.abs(x - y) <= atol + rtol * builtins.abs(y)
    return asarray(a)._binop(asarray(b), _ic, out_dtype=bool_)


def allclose(a: Any, b: Any, rtol: float = 1e-5, atol: float = 1e-8, equal_nan: bool = False) -> bool:
    return bool(all(isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)))


def array_equal(a: Any, b: Any) -> bool:
    aa, bb = asarray(a), asarray(b)
    if aa.shape != bb.shape:
        return False
    return builtins.all(x == y for x, y in zip(aa._data, bb._data))


# ---------------------------------------------------------------------------
# 6. Products & Full General Einsum
# ---------------------------------------------------------------------------

def dot(a: Any, b: Any) -> Any:
    aa, bb = asarray(a), asarray(b)
    if aa.ndim == 0 or bb.ndim == 0:
        return aa * bb
    if aa.ndim == 1 and bb.ndim == 1:
        dt = result_type(aa.dtype, bb.dtype)
        return dt.cast_scalar(builtins.sum(x * y for x, y in zip(aa._data, bb._data)))
    if aa.ndim == 2 and bb.ndim == 2:
        return matmul(aa, bb)
    return tensordot(aa, bb, axes=([-1], [-2 if bb.ndim >= 2 else 0]))


def vdot(a: Any, b: Any) -> Any:
    aa, bb = asarray(a).ravel(), asarray(b).ravel()
    dt = result_type(aa.dtype, bb.dtype)
    acc = dt.cast_scalar(0)
    for x, y in zip(aa._data, bb._data):
        xc = x.conjugate() if isinstance(x, complex) else x
        acc += xc * y
    return dt.cast_scalar(acc)


def outer(a: Any, b: Any) -> SynArray:
    aa, bb = asarray(a).ravel(), asarray(b).ravel()
    dt = result_type(aa.dtype, bb.dtype)
    cast = dt.cast_scalar
    out = [cast(x * y) for x in aa._data for y in bb._data]
    return SynArray(out, (aa.size, bb.size), dt)


def cross(a: Any, b: Any, axis: int = -1) -> SynArray:
    aa, bb = asarray(a), asarray(b)
    dt = result_type(aa.dtype, bb.dtype)
    ax = axis + builtins.max(aa.ndim, bb.ndim) if axis < 0 else axis
    sh = broadcast_shapes(aa.shape, bb.shape)
    ab = moveaxis(broadcast_to(aa, sh), ax, -1)
    bb2 = moveaxis(broadcast_to(bb, sh), ax, -1)
    outer_n = ab.size // 3
    cast = dt.cast_scalar
    out = []
    for i in range(outer_n):
        a0, a1, a2 = ab._data[3 * i : 3 * i + 3]
        b0, b1, b2 = bb2._data[3 * i : 3 * i + 3]
        out.extend([
            cast(a1 * b2 - a2 * b1),
            cast(a2 * b0 - a0 * b2),
            cast(a0 * b1 - a1 * b0),
        ])
    return moveaxis(SynArray(out, ab.shape, dt), -1, ax)


def kron(a: Any, b: Any) -> SynArray:
    aa, bb = asarray(a), asarray(b)
    dt = result_type(aa.dtype, bb.dtype)
    nd = builtins.max(aa.ndim, bb.ndim)
    if aa.ndim < nd:
        aa = aa.reshape((1,) * (nd - aa.ndim) + aa.shape)
    if bb.ndim < nd:
        bb = bb.reshape((1,) * (nd - bb.ndim) + bb.shape)
    out_sh = tuple(sa * sb for sa, sb in zip(aa.shape, bb.shape))
    ast = _strides(aa.shape)
    bst = _strides(bb.shape)
    cast = dt.cast_scalar
    n = _numel(out_sh)
    out = [None] * n
    for i in range(n):
        c = _unravel(i, out_sh)
        ca = tuple(ci // sb for ci, sb in zip(c, bb.shape))
        cb = tuple(ci % sb for ci, sb in zip(c, bb.shape))
        out[i] = cast(aa._data[_ravel(ca, ast)] * bb._data[_ravel(cb, bst)])
    return SynArray(out, out_sh, dt)


def tensordot(a: Any, b: Any, axes: Any = 2) -> SynArray:
    aa, bb = asarray(a), asarray(b)
    if isinstance(axes, int):
        k = int(axes)
        axes_a = list(range(aa.ndim - k, aa.ndim))
        axes_b = list(range(0, k))
    else:
        ax_a, ax_b = axes
        axes_a = [ax_a] if isinstance(ax_a, int) else list(ax_a)
        axes_b = [ax_b] if isinstance(ax_b, int) else list(ax_b)
        axes_a = [x + aa.ndim if x < 0 else x for x in axes_a]
        axes_b = [x + bb.ndim if x < 0 else x for x in axes_b]
    free_a = [i for i in range(aa.ndim) if i not in axes_a]
    free_b = [i for i in range(bb.ndim) if i not in axes_b]
    new_a = aa.transpose(free_a + axes_a)
    new_b = bb.transpose(axes_b + free_b)
    m = _numel(tuple(aa.shape[i] for i in free_a))
    k = _numel(tuple(aa.shape[i] for i in axes_a))
    n = _numel(tuple(bb.shape[i] for i in free_b))
    res = matmul(new_a.reshape(m, k), new_b.reshape(k, n))
    out_sh = tuple(aa.shape[i] for i in free_a) + tuple(bb.shape[i] for i in free_b)
    return res.reshape(*out_sh) if out_sh else SynArray([res._data[0]], (), res.dtype)


def vander(x: Any, N: Optional[int] = None, increasing: bool = False) -> SynArray:
    arr = asarray(x).ravel()
    m = arr.size
    n = m if N is None else int(N)
    dt = arr.dtype
    cast = dt.cast_scalar
    exps = list(range(n)) if increasing else list(range(n - 1, -1, -1))
    out = [cast(_safe_pow(v, p)) for v in arr._data for p in exps]
    return SynArray(out, (m, n), dt)


def einsum(subscripts: str, *operands: Any) -> SynArray:
    """Einstein summation delegating f32 contractions to L3 Rust `_core.tensor.einsum`."""
    ops = [asarray(o) for o in operands]
    dt = result_type(*(o.dtype for o in ops))
    if dt == float32 and builtins.all(o.ndim >= 1 for o in ops):
        try:
            t_ops = [o.to_synop_tensor() for o in ops]
            t_res = _core.tensor.einsum(subscripts, t_ops)
            return SynArray.from_synop_tensor(t_res)
        except Exception:
            pass
    eq = subscripts.replace(" ", "")
    if "->" in eq:
        lhs, rhs = eq.split("->", 1)
        in_subs_raw = lhs.split(",")
        explicit_out = True
    else:
        in_subs_raw = eq.split(",")
        rhs = ""
        explicit_out = False

    # Expand Ellipsis '...' into unique fresh axis labels
    used_chars = set(eq.replace(".", "").replace(",", "").replace("->", ""))
    fresh_pool = [chr(c) for c in range(ord("A"), ord("Z") + 1) if chr(c) not in used_chars] + [
        chr(c) for c in range(ord("a"), ord("z") + 1) if chr(c) not in used_chars
    ]
    ell_dims = 0
    for s, op in zip(in_subs_raw, ops):
        if "..." in s:
            ell_dims = builtins.max(ell_dims, op.ndim - (len(s) - 3))
    ell_labels = "".join(fresh_pool[:ell_dims])
    in_subs = [s.replace("...", ell_labels[: op.ndim - (len(s) - 3)]) if "..." in s else s for s, op in zip(in_subs_raw, ops)]
    if explicit_out:
        out_sub = rhs.replace("...", ell_labels)
    else:
        counts: dict[str, int] = {}
        for s in in_subs:
            for ch in s:
                counts[ch] = counts.get(ch, 0) + 1
        out_sub = ell_labels + "".join(sorted(ch for ch, cnt in counts.items() if cnt == 1 and ch not in ell_labels))

    # Map each label -> dimension size
    dim_sizes: dict[str, int] = {}
    for s, op in zip(in_subs, ops):
        for ch, sz in zip(s, op.shape):
            if ch in dim_sizes and dim_sizes[ch] != sz and dim_sizes[ch] != 1 and sz != 1:
                raise ValueError(f"einsum dimension mismatch on '{ch}': {dim_sizes[ch]} vs {sz}")
            dim_sizes[ch] = builtins.max(dim_sizes.get(ch, 1), sz)

    # Fast 2-operand contraction via matmul when possible
    all_labels = list(dict.fromkeys("".join(in_subs)))
    sum_labels = [ch for ch in all_labels if ch not in out_sub]
    out_shape = tuple(dim_sizes[ch] for ch in out_sub)
    sum_shape = tuple(dim_sizes[ch] for ch in sum_labels)

    # Build lookup tables mapping (out_coords + sum_coords) -> stride in each operand
    label_pos = {ch: i for i, ch in enumerate(list(out_sub) + sum_labels)}
    op_strides = []
    for s, op in zip(in_subs, ops):
        st = _strides(op.shape)
        # Map each index in (out_sub + sum_labels) to stride contribution
        contrib = [0] * len(label_pos)
        for ch, s_i, dim_i in zip(s, st, op.shape):
            if dim_i > 1:
                contrib[label_pos[ch]] += s_i
        op_strides.append(tuple(contrib))

    out_n = _numel(out_shape)
    sum_n = _numel(sum_shape)
    n_out_d = len(out_shape)
    n_sum_d = len(sum_shape)
    zero = dt.cast_scalar(0)
    cast = dt.cast_scalar
    out_data = [zero] * out_n

    # Precompute inner sum offsets for each operand
    op_sum_offsets = []
    for contrib in op_strides:
        s_contrib = contrib[n_out_d:]
        if sum_n == 0:
            op_sum_offsets.append([])
        else:
            op_sum_offsets.append([_ravel(_unravel(si, sum_shape), s_contrib) for si in range(sum_n)])

    op_datas = [op._data for op in ops]
    n_ops = len(ops)
    for oi in range(out_n):
        oc = _unravel(oi, out_shape)
        bases = [_ravel(oc, contrib[:n_out_d]) for contrib in op_strides]
        acc = zero
        if n_ops == 1:
            d0, b0, so0 = op_datas[0], bases[0], op_sum_offsets[0]
            for si in range(sum_n):
                acc += d0[b0 + so0[si]]
        elif n_ops == 2:
            d0, d1 = op_datas[0], op_datas[1]
            b0, b1 = bases[0], bases[1]
            so0, so1 = op_sum_offsets[0], op_sum_offsets[1]
            for si in range(sum_n):
                acc += d0[b0 + so0[si]] * d1[b1 + so1[si]]
        else:
            for si in range(sum_n):
                prod_v = op_datas[0][bases[0] + op_sum_offsets[0][si]]
                for k in range(1, n_ops):
                    prod_v *= op_datas[k][bases[k] + op_sum_offsets[k][si]]
                acc += prod_v
        out_data[oi] = cast(acc)

    return SynArray(out_data, out_shape, dt)
