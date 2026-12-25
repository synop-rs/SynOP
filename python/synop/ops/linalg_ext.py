"""Extended linear algebra and tensor-product long-tail operators."""

from __future__ import annotations

from typing import Any, Sequence, Tuple
import numpy as np

from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like


def matrix_power(a: Any, n: int):
    arr = _to_np(a)
    out = np.linalg.matrix_power(arr, int(n))
    return _wrap_like(out.astype(arr.dtype, copy=False), a)


def lu_factor(a: Any) -> Tuple[Any, Any]:
    """Partial-pivoting LU factorization matching `torch.linalg.lu_factor` (1-based pivots)."""
    arr = _to_np(a).astype(np.float64, copy=True)
    orig_dtype = _to_np(a).dtype
    dev = _tensor_device(a)
    batch_shape = arr.shape[:-2]
    m, n = arr.shape[-2], arr.shape[-1]
    k = min(m, n)
    lu_flat = arr.reshape(-1, m, n)
    piv_flat = np.empty((lu_flat.shape[0], k), dtype=np.int32)
    for bi in range(lu_flat.shape[0]):
        mat = lu_flat[bi]
        for j in range(k):
            p = j + int(np.argmax(np.abs(mat[j:, j])))
            piv_flat[bi, j] = p + 1  # 1-based LAPACK / PyTorch convention
            if p != j:
                mat[[j, p], :] = mat[[p, j], :]
            if abs(mat[j, j]) > 0.0:
                mat[j + 1 :, j] /= mat[j, j]
                mat[j + 1 :, j + 1 :] -= np.outer(mat[j + 1 :, j], mat[j, j + 1 :])
    out_dt = orig_dtype if np.issubdtype(orig_dtype, np.floating) else np.float32
    return (
        _from_np(lu_flat.reshape(batch_shape + (m, n)).astype(out_dt), device=dev),
        _from_np(piv_flat.reshape(batch_shape + (k,)), device=dev),
    )


def lstsq(a: Any, b: Any, rcond: float | None = None):
    aa = _to_np(a, dtype=np.float64)
    bb = _to_np(b, dtype=np.float64)
    out_dt = _to_np(a).dtype
    if not np.issubdtype(out_dt, np.floating):
        out_dt = np.float32
    sol, residuals, rank, s = np.linalg.lstsq(aa, bb, rcond=rcond)
    dev = _tensor_device(a)
    return (
        _from_np(sol.astype(out_dt), device=dev),
        _from_np(residuals.astype(out_dt), device=dev),
        _from_np(np.array([rank], dtype=np.int64), device=dev),
        _from_np(s.astype(out_dt), device=dev),
    )


def svdvals(a: Any):
    arr = _to_np(a)
    s = np.linalg.svd(arr, compute_uv=False)
    return _wrap_like(s.astype(arr.dtype if np.issubdtype(arr.dtype, np.floating) else np.float32, copy=False), a)


def eigvals(a: Any):
    arr = _to_np(a)
    w = np.linalg.eigvals(arr)
    dt = np.complex64 if arr.dtype == np.float32 else np.complex128
    return _from_np(w.astype(dt, copy=False), device=_tensor_device(a))


def kron(a: Any, b: Any):
    aa, bb = _to_np(a), _to_np(b)
    return _wrap_like(np.kron(aa, bb), a)


def tensordot(a: Any, b: Any, dims: Any = 2):
    aa, bb = _to_np(a), _to_np(b)
    return _wrap_like(np.tensordot(aa, bb, axes=dims), a)


def vdot(a: Any, b: Any):
    aa, bb = _to_np(a).reshape(-1), _to_np(b).reshape(-1)
    out = np.array([np.vdot(aa, bb)], dtype=np.result_type(aa.dtype, bb.dtype))
    return _from_np(out, device=_tensor_device(a))


def outer(a: Any, b: Any):
    return _wrap_like(np.outer(_to_np(a).reshape(-1), _to_np(b).reshape(-1)), a)


def cross(a: Any, b: Any, dim: int = -1):
    aa, bb = _to_np(a), _to_np(b)
    d = _normalize_dim(dim, aa.ndim)
    return _wrap_like(np.cross(aa, bb, axis=d), a)


def diag_embed(a: Any, offset: int = 0, dim1: int = -2, dim2: int = -1):
    arr = _to_np(a)
    out_ndim = arr.ndim + 1
    d1 = _normalize_dim(dim1, out_ndim)
    d2 = _normalize_dim(dim2, out_ndim)
    n = arr.shape[-1] + abs(offset)
    out = np.zeros(arr.shape[:-1] + (n, n), dtype=arr.dtype)
    idx = np.arange(arr.shape[-1])
    if offset >= 0:
        out[..., idx, idx + offset] = arr
    else:
        out[..., idx - offset, idx] = arr
    # Move last two axes to (d1, d2)
    if (d1, d2) != (out_ndim - 2, out_ndim - 1):
        out = np.moveaxis(out, (-2, -1), (d1, d2))
    return _wrap_like(out, a)


def block_diag(*tensors: Any):
    arrs = [_to_np(t) for t in tensors]
    if not arrs:
        return _from_np(np.empty((0, 0), dtype=np.float32))
    arrs2d = [x.reshape(1, 1) if x.ndim == 0 else (x.reshape(1, -1) if x.ndim == 1 else x) for x in arrs]
    dt = np.result_type(*[x.dtype for x in arrs2d])
    rows = sum(x.shape[0] for x in arrs2d)
    cols = sum(x.shape[1] for x in arrs2d)
    out = np.zeros((rows, cols), dtype=dt)
    r, c = 0, 0
    for x in arrs2d:
        dr, dc = x.shape
        out[r : r + dr, c : c + dc] = x
        r += dr
        c += dc
    return _from_np(out, device=_tensor_device(tensors[0]))


def vander(x: Any, N: int | None = None, increasing: bool = False):
    arr = _to_np(x).reshape(-1)
    out = np.vander(arr, N=N, increasing=increasing)
    return _wrap_like(out.astype(arr.dtype, copy=False), x)


__all__ = [
    "matrix_power",
    "lu_factor",
    "lstsq",
    "svdvals",
    "eigvals",
    "kron",
    "tensordot",
    "vdot",
    "outer",
    "cross",
    "diag_embed",
    "block_diag",
    "vander",
]
