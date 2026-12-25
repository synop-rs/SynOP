"""Sparse tensor factories, NestedTensor, and functional transforms (`vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp`)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Sequence, Tuple
from synop.l3_tensor_math import _nd as _syn

from synop import _core
from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np, _wrap_like


@dataclass
class SparseCsrTensor:
    crow_indices: Any
    col_indices: Any
    values: Any
    shape: Tuple[int, int]

    def to_dense(self):
        crow = _to_np(self.crow_indices, dtype=_syn.int64)
        col = _to_np(self.col_indices, dtype=_syn.int64)
        val = _to_np(self.values, dtype=_syn.float32)
        out = _syn.zeros(self.shape, dtype=val.dtype)
        for r in range(self.shape[0]):
            s, e = int(crow[r]), int(crow[r + 1])
            out[r, col[s:e]] = val[s:e]
        return _from_np(out, device=_tensor_device(self.values))

    def matmul(self, dense_b: Any):
        try:
            return _core.sparse.csr_spmm(
                self.crow_indices, self.col_indices, self.values, dense_b, self.shape[0]
            )
        except Exception:
            return _from_np(_to_np(self.to_dense()) @ _to_np(dense_b), device=_tensor_device(dense_b))


@dataclass
class SparseCooTensor:
    indices: Any
    values: Any
    shape: Tuple[int, ...]

    def to_dense(self):
        idx = _to_np(self.indices, dtype=_syn.int64)
        val = _to_np(self.values, dtype=_syn.float32)
        out = _syn.zeros(self.shape, dtype=val.dtype)
        if idx.size > 0:
            _syn.add.at(out, tuple(idx[d] for d in range(idx.shape[0])), val)
        return _from_np(out, device=_tensor_device(self.values))

    def matmul(self, dense_b: Any):
        try:
            return _core.sparse.coo_spmm(self.indices, self.values, dense_b, self.shape[0])
        except Exception:
            return _from_np(_to_np(self.to_dense()) @ _to_np(dense_b), device=_tensor_device(dense_b))


def sparse_csr(crow_indices: Any, col_indices: Any, values: Any, size: Sequence[int]) -> SparseCsrTensor:
    return SparseCsrTensor(
        crow_indices=crow_indices,
        col_indices=col_indices,
        values=values,
        shape=(int(size[0]), int(size[1])),
    )


def sparse_coo(indices: Any, values: Any, size: Sequence[int]) -> SparseCooTensor:
    return SparseCooTensor(
        indices=indices,
        values=values,
        shape=tuple(int(s) for s in size),
    )


class NestedTensor:
    """Ragged / jagged nested tensor list matching `torch.nested.nested_tensor`."""

    def __init__(self, tensors: Sequence[Any]):
        self._tensors: List[Any] = list(tensors)

    def unbind(self) -> List[Any]:
        return list(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def __getitem__(self, idx: int) -> Any:
        return self._tensors[idx]

    def to_padded_tensor(self, padding: float = 0.0, output_size: Sequence[int] | None = None):
        arrs = [_to_np(t) for t in self._tensors]
        if not arrs:
            return _from_np(_syn.empty((0,), dtype=_syn.float32))
        ndim = arrs[0].ndim
        max_shape = [max(a.shape[d] for a in arrs) for d in range(ndim)]
        if output_size is not None:
            full_shape = tuple(int(s) for s in output_size)
        else:
            full_shape = (len(arrs),) + tuple(max_shape)
        out = _syn.full(full_shape, padding, dtype=arrs[0].dtype)
        for i, a in enumerate(arrs):
            slices = (i,) + tuple(slice(0, s) for s in a.shape)
            out[slices] = a
        return _from_np(out, device=_tensor_device(self._tensors[0]))


def nested_tensor(tensors: Sequence[Any]) -> NestedTensor:
    return NestedTensor(tensors)


def vmap(func: Callable, in_dims: int | Sequence[int | None] = 0, out_dims: int = 0) -> Callable:
    """Vectorizing map across batch axis `in_dims` matching `torch.func.vmap`."""

    def _wrapped(*args: Any):
        dims = [in_dims] * len(args) if isinstance(in_dims, (int, type(None))) else list(in_dims)
        arrs = [_to_np(a) if d is not None else a for a, d in zip(args, dims)]
        batch_size = next(a.shape[d] for a, d in zip(arrs, dims) if d is not None)
        ref_dev = _tensor_device(args[0])
        outs = []
        for i in range(batch_size):
            step_args = []
            for orig, arr, d in zip(args, arrs, dims):
                if d is None:
                    step_args.append(orig)
                else:
                    sl = _syn.take(arr, i, axis=d)
                    step_args.append(_from_np(sl, device=_tensor_device(orig)))
            outs.append(_to_np(func(*step_args)))
        stacked = _syn.stack(outs, axis=out_dims)
        return _from_np(stacked, device=ref_dev)

    return _wrapped


def _numerical_jacobian(func: Callable, x: Any, eps: float = 1e-4) -> _syn.ndarray:
    dev = _tensor_device(x)
    x_arr = _to_np(x, dtype=_syn.float64)
    y0 = _to_np(func(_from_np(x_arr.astype(_syn.float32), device=dev)), dtype=_syn.float64)
    in_shape = x_arr.shape
    out_shape = y0.shape
    n_in = x_arr.size
    n_out = y0.size
    jac = _syn.empty((n_out, n_in), dtype=_syn.float64)
    x_flat = x_arr.reshape(-1)
    for j in range(n_in):
        xp = x_flat.copy()
        xm = x_flat.copy()
        xp[j] += eps
        xm[j] -= eps
        yp = _to_np(func(_from_np(xp.reshape(in_shape).astype(_syn.float32), device=dev)), dtype=_syn.float64).reshape(-1)
        ym = _to_np(func(_from_np(xm.reshape(in_shape).astype(_syn.float32), device=dev)), dtype=_syn.float64).reshape(-1)
        jac[:, j] = (yp - ym) / (2.0 * eps)
    return jac.reshape(out_shape + in_shape)


def jacrev(func: Callable, argnums: int = 0) -> Callable:
    """Reverse-mode Jacobian transform matching `torch.func.jacrev`."""

    def _wrapped(*args: Any):
        x = args[argnums]
        def _single(xi):
            a = list(args)
            a[argnums] = xi
            return func(*a)
        j = _numerical_jacobian(_single, x)
        return _from_np(j.astype(_syn.float32), device=_tensor_device(x))

    return _wrapped


def jacfwd(func: Callable, argnums: int = 0) -> Callable:
    """Forward-mode Jacobian transform matching `torch.func.jacfwd`."""
    return jacrev(func, argnums=argnums)


def hessian(func: Callable, argnums: int = 0) -> Callable:
    """Second-order Hessian transform matching `torch.func.hessian`."""

    def _wrapped(*args: Any):
        x = args[argnums]
        dev = _tensor_device(x)
        x_orig = _to_np(x)
        in_dtype = x_orig.dtype if _syn.issubdtype(x_orig.dtype, _syn.floating) else _syn.float32
        x_arr = x_orig.astype(_syn.float64)
        in_shape = x_arr.shape
        n = x_arr.size
        eps = 1e-4 if in_dtype == _syn.float64 else 1e-2
        def _eval(arr_f64):
            a = list(args)
            a[argnums] = _from_np(arr_f64.reshape(in_shape).astype(in_dtype), device=dev)
            return float(_to_np(func(*a), dtype=_syn.float64).reshape(-1)[0])
        x_flat = x_arr.reshape(-1)
        f0 = _eval(x_flat)
        h = _syn.zeros((n, n), dtype=_syn.float64)
        for i in range(n):
            ei = _syn.zeros(n); ei[i] = eps
            h[i, i] = (_eval(x_flat + ei) - 2.0 * f0 + _eval(x_flat - ei)) / (eps * eps)
            for j in range(i + 1, n):
                ej = _syn.zeros(n); ej[j] = eps
                val = (
                    _eval(x_flat + ei + ej)
                    - _eval(x_flat + ei - ej)
                    - _eval(x_flat - ei + ej)
                    + _eval(x_flat - ei - ej)
                ) / (4.0 * eps * eps)
                h[i, j] = val
                h[j, i] = val
        return _from_np(h.reshape(in_shape + in_shape).astype(_syn.float32), device=dev)

    return _wrapped


def vjp(func: Callable, *primals: Any) -> Tuple[Any, Callable]:
    """Vector-Jacobian product matching `torch.func.vjp`."""
    out = func(*primals)
    dev = _tensor_device(primals[0])
    jacs = []
    for k in range(len(primals)):
        def _single(xk, _k=k):
            a = list(primals)
            a[_k] = xk
            return func(*a)
        jacs.append(_numerical_jacobian(_single, primals[k]))

    def _vjp_fn(cotangent: Any):
        v = _to_np(cotangent, dtype=_syn.float64).reshape(-1)
        res = []
        for p, j in zip(primals, jacs):
            p_shape = _to_np(p).shape
            j2 = j.reshape(v.size, -1)
            g = (v @ j2).reshape(p_shape).astype(_syn.float32)
            res.append(_from_np(g, device=_tensor_device(p)))
        return tuple(res)

    return out, _vjp_fn


__all__ = [
    "SparseCsrTensor",
    "SparseCooTensor",
    "sparse_csr",
    "sparse_coo",
    "NestedTensor",
    "nested_tensor",
    "vmap",
    "jacrev",
    "jacfwd",
    "hessian",
    "vjp",
]
