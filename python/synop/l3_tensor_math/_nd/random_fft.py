"""SynOP Native Deterministic RNG, N-D FFT, and Stride Utilities (`synop._nd.random_fft`) — 100% NumPy-free."""

from __future__ import annotations

import cmath
import math
from typing import Any, List, Optional, Sequence, Tuple, Union

from synop import _core
from synop.l3_tensor_math._nd.core import (
    SynArray,
    _norm_shape,
    _numel,
    _ravel,
    _strides,
    _unravel,
    asarray,
    complex128,
    dtype,
    float64,
    int64,
)
from synop.l3_tensor_math._nd.ops import moveaxis


# ---------------------------------------------------------------------------
# 1. Deterministic SplitMix64 Generator (NumPy Generator API compatible)
# ---------------------------------------------------------------------------

class Generator:
    """Stateless-reproducible PRNG backed directly by L0 Rust `_core.dtype.PhiloxRng`."""

    def __init__(self, seed: Optional[int] = None) -> None:
        if seed is None:
            import time
            seed = int(time.time_ns())
        s64 = int(seed) & 0xFFFFFFFFFFFFFFFF
        self._rng = _core.dtype.PhiloxRng(s64, 0)
        self._spare_norm: Optional[float] = None

    def _next_u64(self) -> int:
        return int(self._rng.next_u64())

    def _next_u01(self) -> float:
        return float(self._rng.next_open01_f64())

    def _next_std_normal(self) -> float:
        if self._spare_norm is not None:
            v = self._spare_norm
            self._spare_norm = None
            return v
        u1 = max(self._next_u01(), 1e-15)
        u2 = self._next_u01()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2.0 * math.pi * u2
        self._spare_norm = r * math.sin(theta)
        return r * math.cos(theta)

    def _emit(self, fn, size: Any, dt=float64) -> Any:
        if size is None:
            return dt.cast_scalar(fn())
        sh = _norm_shape(size)
        n = _numel(sh)
        cast = dt.cast_scalar
        return SynArray([cast(fn()) for _ in range(n)], sh, dt)

    def random(self, size: Any = None, dtype: Any = float64) -> Any:
        return self._emit(self._next_u01, size, globals()["dtype"](dtype))

    def uniform(self, low: float = 0.0, high: float = 1.0, size: Any = None) -> Any:
        lo, span = float(low), float(high) - float(low)
        return self._emit(lambda: lo + span * self._next_u01(), size, float64)

    def normal(self, loc: Any = 0.0, scale: Any = 1.0, size: Any = None) -> Any:
        if isinstance(loc, SynArray) or isinstance(scale, SynArray):
            from synop.l3_tensor_math._nd.core import broadcast_shapes, broadcast_to
            ma, sa = asarray(loc, dtype=float64), asarray(scale, dtype=float64)
            sh = _norm_shape(size) if size is not None else broadcast_shapes(ma.shape, sa.shape)
            mb, sb = broadcast_to(ma, sh), broadcast_to(sa, sh)
            return SynArray([float(m) + float(s) * self._next_std_normal() for m, s in zip(mb._data, sb._data)], sh, float64)
        mu, sd = float(loc), float(scale)
        return self._emit(lambda: mu + sd * self._next_std_normal(), size, float64)

    def standard_normal(self, size: Any = None, dtype: Any = float64) -> Any:
        return self._emit(self._next_std_normal, size, globals()["dtype"](dtype))

    def integers(self, low: int, high: Optional[int] = None, size: Any = None, dtype: Any = int64, endpoint: bool = False) -> Any:
        if high is None:
            lo, hi = 0, int(low)
        else:
            lo, hi = int(low), int(high)
        if endpoint:
            hi += 1
        span = hi - lo
        if span <= 0:
            raise ValueError("low >= high in integers()")
        return self._emit(lambda: lo + (self._next_u64() % span), size, globals()["dtype"](dtype))

    def permutation(self, x: Any) -> SynArray:
        if isinstance(x, int):
            arr = [int(i) for i in self._rng.shuffle_indices(int(x))]
            return SynArray(arr, (len(arr),), int64)
        a = asarray(x)
        n = a.shape[0]
        order = self.permutation(n)
        return a[order]

    def shuffle(self, x: Any) -> None:
        if isinstance(x, list):
            for i in range(len(x) - 1, 0, -1):
                j = self._next_u64() % (i + 1)
                x[i], x[j] = x[j], x[i]
        elif isinstance(x, SynArray):
            order = self.permutation(x.shape[0])
            shuffled = x[order]
            x._data[:] = shuffled._data

    def choice(self, a: Any, size: Any = None, replace: bool = True, p: Any = None) -> Any:
        if isinstance(a, int):
            pop = list(range(int(a)))
            dt = int64
        else:
            arr = asarray(a).ravel()
            pop = arr._data
            dt = arr.dtype
        n = len(pop)
        probs = None
        if p is not None:
            pa = asarray(p, dtype=float64).ravel()._data
            s = sum(pa)
            probs = [v / s for v in pa]
        if size is None:
            if probs is None:
                return pop[self._next_u64() % n]
            u = self._next_u01()
            cdf = 0.0
            for idx, pr in enumerate(probs):
                cdf += pr
                if u <= cdf:
                    return pop[idx]
            return pop[-1]
        sh = _norm_shape(size)
        k = _numel(sh)
        if replace:
            if probs is None:
                out = [pop[self._next_u64() % n] for _ in range(k)]
            else:
                cdf = []
                acc = 0.0
                for pr in probs:
                    acc += pr
                    cdf.append(acc)
                import bisect
                out = [pop[min(bisect.bisect_left(cdf, self._next_u01()), n - 1)] for _ in range(k)]
        else:
            if k > n:
                raise ValueError("Cannot take a larger sample than population when replace=False")
            if probs is None:
                idxs = self.permutation(n)._data[:k]
                out = [pop[i] for i in idxs]
            else:
                avail = list(range(n))
                w = list(probs)
                out = []
                for _ in range(k):
                    tot = sum(w)
                    u = self._next_u01() * tot
                    acc = 0.0
                    pick = len(avail) - 1
                    for j, wj in enumerate(w):
                        acc += wj
                        if u <= acc:
                            pick = j
                            break
                    out.append(pop[avail.pop(pick)])
                    w.pop(pick)
        return SynArray(out, sh, dt)

    def exponential(self, scale: float = 1.0, size: Any = None) -> Any:
        sc = float(scale)
        return self._emit(lambda: -sc * math.log(max(1.0 - self._next_u01(), 1e-15)), size, float64)

    def _next_gamma(self, shape: float) -> float:
        # Marsaglia & Tsang's method
        a = float(shape)
        if a < 1.0:
            u = max(self._next_u01(), 1e-15)
            return self._next_gamma(a + 1.0) * (u ** (1.0 / a))
        d = a - 1.0 / 3.0
        c = 1.0 / math.sqrt(9.0 * d)
        while True:
            x = self._next_std_normal()
            v = 1.0 + c * x
            if v <= 0.0:
                continue
            v = v * v * v
            u = self._next_u01()
            if u < 1.0 - 0.0331 * (x * x) * (x * x):
                return d * v
            if math.log(max(u, 1e-15)) < 0.5 * x * x + d * (1.0 - v + math.log(v)):
                return d * v

    def gamma(self, shape: float, scale: float = 1.0, size: Any = None) -> Any:
        sh_p, sc = float(shape), float(scale)
        return self._emit(lambda: self._next_gamma(sh_p) * sc, size, float64)

    def beta(self, a: float, b: float, size: Any = None) -> Any:
        aa, bb = float(a), float(b)
        def _b() -> float:
            x = self._next_gamma(aa)
            y = self._next_gamma(bb)
            return x / (x + y) if (x + y) > 0 else 0.5
        return self._emit(_b, size, float64)

    def poisson(self, lam: Any = 1.0, size: Any = None) -> Any:
        def _p1(l: float) -> int:
            if l <= 0.0:
                return 0
            if l < 30.0:
                L = math.exp(-l)
                k, p = 0, 1.0
                while p > L:
                    k += 1
                    p *= self._next_u01()
                return k - 1
            return max(0, int(round(l + math.sqrt(l) * self._next_std_normal())))

        if isinstance(lam, SynArray):
            if size is not None:
                from synop.l3_tensor_math._nd.core import broadcast_to
                la = broadcast_to(lam, _norm_shape(size))
            else:
                la = lam
            return SynArray([_p1(float(v)) for v in la._data], la._shape, int64)
        l = float(lam)
        return self._emit(lambda: _p1(l), size, int64)

    def dirichlet(self, alpha: Any, size: Any = None) -> SynArray:
        a = asarray(alpha, dtype=float64).ravel()._data
        k = len(a)
        def _draw() -> List[float]:
            gs = [self._next_gamma(float(ai)) for ai in a]
            tot = sum(gs)
            return [g / tot if tot > 0 else 1.0 / k for g in gs]
        if size is None:
            return SynArray(_draw(), (k,), float64)
        sh = _norm_shape(size)
        n = _numel(sh)
        out: List[float] = []
        for _ in range(n):
            out.extend(_draw())
        return SynArray(out, sh + (k,), float64)

    def binomial(self, n: Any, p: Any, size: Any = None) -> Any:
        def _bin1(nn: int, pp: float) -> int:
            if nn <= 0 or pp <= 0.0:
                return 0
            if pp >= 1.0:
                return nn
            return sum(1 for _ in range(nn) if self._next_u01() < pp)

        if isinstance(n, SynArray) or isinstance(p, SynArray):
            from synop.l3_tensor_math._nd.core import broadcast_shapes, broadcast_to
            na, pa = asarray(n, dtype=int64), asarray(p, dtype=float64)
            sh = _norm_shape(size) if size is not None else broadcast_shapes(na.shape, pa.shape)
            nb, pb = broadcast_to(na, sh), broadcast_to(pa, sh)
            return SynArray([_bin1(int(nv), float(pv)) for nv, pv in zip(nb._data, pb._data)], sh, int64)
        nn, pp = int(n), float(p)
        return self._emit(lambda: _bin1(nn, pp), size, int64)


_GLOBAL_RNG = Generator(0)


class _RandomModule:
    Generator = Generator

    @staticmethod
    def default_rng(seed: Optional[int] = None) -> Generator:
        return Generator(seed)

    @staticmethod
    def seed(s: Optional[int] = None) -> None:
        global _GLOBAL_RNG
        _GLOBAL_RNG = Generator(s)

    @staticmethod
    def randn(*dims: int) -> Any:
        if not dims:
            return _GLOBAL_RNG.standard_normal(None)
        return _GLOBAL_RNG.standard_normal(dims)


random = _RandomModule()


# ---------------------------------------------------------------------------
# 2. Native N-D FFT (`fftn`, `ifftn`, `fftshift`) — Radix-2 Cooley-Tukey + Exact DFT
# ---------------------------------------------------------------------------

def _fft_1d_list(x: List[complex], inverse: bool = False) -> List[complex]:
    n = len(x)
    if n <= 1:
        return list(x)
    sign = 1.0 if inverse else -1.0
    if (n & (n - 1)) == 0:
        # Iterative radix-2 Cooley-Tukey FFT
        a = list(x)
        j = 0
        for i in range(1, n):
            bit = n >> 1
            while j & bit:
                j ^= bit
                bit >>= 1
            j ^= bit
            if i < j:
                a[i], a[j] = a[j], a[i]
        length = 2
        while length <= n:
            ang = sign * 2.0 * math.pi / length
            wlen = complex(math.cos(ang), math.sin(ang))
            half = length // 2
            for i in range(0, n, length):
                w = 1.0 + 0.0j
                for k in range(half):
                    u = a[i + k]
                    v = a[i + k + half] * w
                    a[i + k] = u + v
                    a[i + k + half] = u - v
                    w *= wlen
            length <<= 1
        if inverse:
            inv_n = 1.0 / n
            return [v * inv_n for v in a]
        return a
    # Exact DFT for non-power-of-2 sizes
    two_pi = sign * 2.0 * math.pi / n
    out = [0j] * n
    for k in range(n):
        acc = 0j
        ang_k = two_pi * k
        for m in range(n):
            ang = ang_k * m
            acc += x[m] * complex(math.cos(ang), math.sin(ang))
        out[k] = acc / n if inverse else acc
    return out


def _fft_along_axis(arr: SynArray, axis: int, n_out: Optional[int], inverse: bool) -> SynArray:
    ax = axis + arr.ndim if axis < 0 else axis
    m = moveaxis(arr.astype(complex128, copy=False), ax, -1)
    in_len = m.shape[-1]
    target = in_len if n_out is None else int(n_out)
    outer_sh = m.shape[:-1]
    outer_n = _numel(outer_sh)
    # Delegate power-of-2 transforms directly to L2 Rust `_core.fft.{fft, ifft}`!
    if target >= 2 and (target & (target - 1)) == 0 and outer_n > 0:
        flat_ri: List[float] = []
        for o in range(outer_n):
            row = m._data[o * in_len : (o + 1) * in_len]
            for j in range(target):
                v = complex(row[j]) if j < in_len else 0j
                flat_ri.append(float(v.real))
                flat_ri.append(float(v.imag))
        t_in = _core.Tensor.from_list(flat_ri, [outer_n, target, 2])
        t_out = _core.fft.ifft(t_in) if inverse else _core.fft.fft(t_in)
        raw_ri = t_out.tolist()
        out_data = [complex(raw_ri[2 * i], raw_ri[2 * i + 1]) for i in range(outer_n * target)]
        res = SynArray(out_data, outer_sh + (target,), complex128)
        return moveaxis(res, -1, ax)
    out_data = []
    for o in range(outer_n):
        row = [complex(v) for v in m._data[o * in_len : (o + 1) * in_len]]
        if target < in_len:
            row = row[:target]
        elif target > in_len:
            row = row + [0j] * (target - in_len)
        out_data.extend(_fft_1d_list(row, inverse=inverse))
    res = SynArray(out_data, outer_sh + (target,), complex128)
    return moveaxis(res, -1, ax)


def _fftn_impl(a: Any, s: Optional[Sequence[int]], axes: Optional[Sequence[int]], norm: Optional[str], inverse: bool) -> SynArray:
    cur = asarray(a, dtype=complex128)
    if axes is None:
        ax_list = list(range(cur.ndim)) if s is None else list(range(cur.ndim - len(s), cur.ndim))
    else:
        ax_list = [ax + cur.ndim if ax < 0 else ax for ax in axes]
    s_list = [None] * len(ax_list) if s is None else [int(v) for v in s]
    n_total = 1
    for ax, n_i in zip(ax_list, s_list):
        cur = _fft_along_axis(cur, ax, n_i, inverse=inverse)
        n_total *= cur.shape[ax]
    if norm == "ortho" and n_total > 0:
        scale = math.sqrt(n_total) if inverse else (1.0 / math.sqrt(n_total))
        cur = SynArray([v * scale for v in cur._data], cur._shape, complex128)
    elif norm == "forward" and n_total > 0:
        scale = float(n_total) if inverse else (1.0 / n_total)
        cur = SynArray([v * scale for v in cur._data], cur._shape, complex128)
    return cur


class _FftModule:
    @staticmethod
    def fftn(a: Any, s: Optional[Sequence[int]] = None, axes: Optional[Sequence[int]] = None, norm: Optional[str] = None) -> SynArray:
        return _fftn_impl(a, s, axes, norm, inverse=False)

    @staticmethod
    def ifftn(a: Any, s: Optional[Sequence[int]] = None, axes: Optional[Sequence[int]] = None, norm: Optional[str] = None) -> SynArray:
        return _fftn_impl(a, s, axes, norm, inverse=True)

    @staticmethod
    def fftshift(x: Any, axes: Any = None) -> SynArray:
        arr = asarray(x)
        if axes is None:
            ax_list = list(range(arr.ndim))
        elif isinstance(axes, int):
            ax_list = [axes + arr.ndim if axes < 0 else axes]
        else:
            ax_list = [ax + arr.ndim if ax < 0 else ax for ax in axes]
        cur = arr
        for ax in ax_list:
            n = cur.shape[ax]
            shift = n // 2
            m = moveaxis(cur, ax, -1)
            k = m.shape[-1]
            out = []
            for i in range(m.size // k if k else 0):
                row = m._data[i * k : (i + 1) * k]
                out.extend(row[k - shift :] + row[: k - shift])
            cur = moveaxis(SynArray(out, m.shape, cur.dtype), -1, ax)
        return cur


fft = _FftModule()


# ---------------------------------------------------------------------------
# 3. Stride Tricks (used by `io_pytorch` for non-contiguous PyTorch views)
# ---------------------------------------------------------------------------

class _StrideTricks:
    @staticmethod
    def as_strided(x: SynArray, shape: Sequence[int], strides: Sequence[int]) -> SynArray:
        arr = asarray(x)
        sh = tuple(int(s) for s in shape)
        elem_strides = tuple(int(st) // arr.itemsize for st in strides)
        n = _numel(sh)
        out = [arr._data[_ravel(_unravel(i, sh), elem_strides)] for i in range(n)]
        return SynArray(out, sh, arr.dtype)


class _LibModule:
    stride_tricks = _StrideTricks()


lib = _LibModule()
