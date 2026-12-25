"""Extended linear algebra and tensor-product long-tail operators."""

from __future__ import annotations

from typing import Any, Sequence, Tuple
import numpy as np

from synop import analysis as _sanalysis, linalg as _slinalg
from synop._core import compute as _compute
from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like


def _matmul_2d_synop(a_f32: np.ndarray, b_f32: np.ndarray) -> np.ndarray:
    out = _compute.matmul(_from_np(np.ascontiguousarray(a_f32, dtype=np.float32)), _from_np(np.ascontiguousarray(b_f32, dtype=np.float32)))
    return _to_np(out, dtype=np.float32)


def matrix_power(a: Any, n: int):
    """Matrix integer power backed by SynOP Rust `linalg.inv` and `_core.compute.matmul`."""
    arr = _to_np(a)
    orig_dt = arr.dtype
    batch_shape = arr.shape[:-2]
    m = arr.shape[-1]
    flat = arr.astype(np.float32, copy=False).reshape(-1, m, m)
    exp = int(n)
    out = np.empty_like(flat, dtype=np.float32)
    for bi in range(flat.shape[0]):
        base = flat[bi]
        k = exp
        if k == 0:
            out[bi] = np.eye(m, dtype=np.float32)
            continue
        if k < 0:
            base = _to_np(_slinalg.inv(_from_np(np.ascontiguousarray(base))), dtype=np.float32)
            k = -k
        acc = np.eye(m, dtype=np.float32)
        cur = base
        while k > 0:
            if k & 1:
                acc = _matmul_2d_synop(acc, cur)
            k >>= 1
            if k > 0:
                cur = _matmul_2d_synop(cur, cur)
        out[bi] = acc
    out_dt = orig_dt if np.issubdtype(orig_dt, np.floating) else np.float32
    return _wrap_like(out.reshape(batch_shape + (m, m)).astype(out_dt, copy=False), a)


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
    """Minimum-norm least squares backed by SynOP Rust `synop.linalg.svd`."""
    aa = _to_np(a, dtype=np.float64)
    bb = _to_np(b, dtype=np.float64)
    orig_dt = _to_np(a).dtype
    out_dt = orig_dt if np.issubdtype(orig_dt, np.floating) else np.float32
    b_is_1d = bb.ndim == 1
    b_mat = bb[:, None] if b_is_1d else bb
    m, n = aa.shape
    u_t, s_t, vt_t = _slinalg.svd(_from_np(aa.astype(np.float32)), full_matrices=False)
    u = _to_np(u_t, dtype=np.float64)
    s = _to_np(s_t, dtype=np.float64).reshape(-1)
    vt = _to_np(vt_t, dtype=np.float64)
    tol = (max(m, n) * np.finfo(np.float32).eps) if rcond is None else float(rcond)
    cutoff = tol * (float(s[0]) if s.size else 0.0)
    mask = s > cutoff
    rank = int(np.count_nonzero(mask))
    s_inv = np.where(mask, 1.0 / np.where(mask, s, 1.0), 0.0)
    sol = vt.T @ (s_inv[:, None] * (u.T @ b_mat))
    if m > n and rank == n:
        diff = aa @ sol - b_mat
        residuals = np.sum(diff * diff, axis=0)
    else:
        residuals = np.empty((0,), dtype=np.float64)
    if b_is_1d:
        sol = sol.reshape(-1)
    dev = _tensor_device(a)
    return (
        _from_np(sol.astype(out_dt), device=dev),
        _from_np(residuals.astype(out_dt), device=dev),
        _from_np(np.array([rank], dtype=np.int64), device=dev),
        _from_np(s.astype(out_dt), device=dev),
    )


def svdvals(a: Any):
    """Singular values backed by SynOP Rust `synop.linalg.svd`."""
    arr = _to_np(a)
    orig_dt = arr.dtype
    batch_shape = arr.shape[:-2]
    m, n = arr.shape[-2], arr.shape[-1]
    k = min(m, n)
    flat = arr.astype(np.float32, copy=False).reshape(-1, m, n)
    out = np.empty((flat.shape[0], k), dtype=np.float32)
    for bi in range(flat.shape[0]):
        _, s_t, _ = _slinalg.svd(_from_np(np.ascontiguousarray(flat[bi])), full_matrices=False)
        out[bi] = _to_np(s_t, dtype=np.float32).reshape(-1)
    out_dt = orig_dt if np.issubdtype(orig_dt, np.floating) else np.float32
    return _wrap_like(out.reshape(batch_shape + (k,)).astype(out_dt, copy=False), a)


def _hessenberg_reduce(a: np.ndarray) -> np.ndarray:
    """Reduces square matrix `a` to upper Hessenberg form via Householder reflections (`synop.analysis.vector_norm`)."""
    h = a.astype(np.float64, copy=True)
    n = h.shape[0]
    for k in range(n - 2):
        x = h[k + 1 :, k].copy()
        nx = float(_sanalysis.vector_norm(x.tolist(), "l2"))
        if nx <= 1e-15:
            continue
        sign = 1.0 if x[0] >= 0.0 else -1.0
        x[0] += sign * nx
        vx = float(_sanalysis.vector_norm(x.tolist(), "l2"))
        if vx <= 1e-15:
            continue
        v = x / vx
        h[k + 1 :, k:] -= 2.0 * np.outer(v, v @ h[k + 1 :, k:])
        h[:, k + 1 :] -= 2.0 * np.outer(h[:, k + 1 :] @ v, v)
    return h


def _francis_qr_eigvals_2d(mat: np.ndarray) -> np.ndarray:
    """Computes exact real & complex eigenvalues via `synop.linalg.eigh` (symmetric) or Francis double-shift QR."""
    n = mat.shape[0]
    if n == 0:
        return np.empty((0,), dtype=np.complex128)
    if n == 1:
        return np.array([complex(mat[0, 0])], dtype=np.complex128)
    if np.allclose(mat, mat.T, atol=1e-6):
        w_t, _ = _slinalg.eigh(_from_np(np.ascontiguousarray(mat, dtype=np.float32)))
        return _to_np(w_t, dtype=np.float64).astype(np.complex128)
    h = _hessenberg_reduce(mat)
    eigs: list[complex] = []
    eps = 1e-12
    p = n - 1
    max_iters = 60 * n
    it = 0
    while p >= 0 and it < max_iters:
        it += 1
        if p == 0:
            eigs.append(complex(h[0, 0]))
            break
        # Deflate trailing 1x1 block
        if abs(h[p, p - 1]) <= eps * (abs(h[p - 1, p - 1]) + abs(h[p, p]) + 1e-15):
            eigs.append(complex(h[p, p]))
            p -= 1
            continue
        # Deflate trailing 2x2 block
        if p == 1 or abs(h[p - 1, p - 2]) <= eps * (abs(h[p - 2, p - 2]) + abs(h[p - 1, p - 1]) + 1e-15):
            a11, a12 = h[p - 1, p - 1], h[p - 1, p]
            a21, a22 = h[p, p - 1], h[p, p]
            tr = a11 + a22
            det = a11 * a22 - a12 * a21
            disc = tr * tr - 4.0 * det
            if disc >= 0.0:
                sq = float(np.sqrt(disc))
                eigs.append(complex(0.5 * (tr + sq), 0.0))
                eigs.append(complex(0.5 * (tr - sq), 0.0))
            else:
                sq = float(np.sqrt(-disc))
                eigs.append(complex(0.5 * tr, 0.5 * sq))
                eigs.append(complex(0.5 * tr, -0.5 * sq))
            p -= 2
            continue
        # Find active unreduced submatrix [l..p]
        l = p - 1
        while l > 0:
            if abs(h[l, l - 1]) <= eps * (abs(h[l - 1, l - 1]) + abs(h[l, l]) + 1e-15):
                h[l, l - 1] = 0.0
                break
            l -= 1
        # Francis double-shift implicit QR step on H[l..p, l..p]
        s = h[p - 1, p - 1] + h[p, p]
        t = h[p - 1, p - 1] * h[p, p] - h[p - 1, p] * h[p, p - 1]
        if it % 20 == 0:
            # Exceptional shift to break periodic cycles
            w_sh = abs(h[p, p - 1]) + abs(h[p - 1, p - 2])
            s = 1.5 * w_sh
            t = w_sh * w_sh
        x = h[l, l] * h[l, l] + h[l, l + 1] * h[l + 1, l] - s * h[l, l] + t
        y = h[l + 1, l] * (h[l, l] + h[l + 1, l + 1] - s)
        z = h[l + 1, l] * h[l + 2, l + 1] if (l + 2 <= p) else 0.0
        for k in range(l, p):
            r_end = min(k + 3, p + 1)
            vec = np.array([x, y, z][: r_end - k], dtype=np.float64)
            nv = float(_sanalysis.vector_norm(vec.tolist(), "l2"))
            if nv > 1e-15:
                sign = 1.0 if vec[0] >= 0.0 else -1.0
                vec[0] += sign * nv
                vv = float(_sanalysis.vector_norm(vec.tolist(), "l2"))
                if vv > 1e-15:
                    v = vec / vv
                    c_start = max(k - 1, l)
                    h[k:r_end, c_start : p + 1] -= 2.0 * np.outer(v, v @ h[k:r_end, c_start : p + 1])
                    r_top = min(k + 4, p + 1)
                    h[l:r_top, k:r_end] -= 2.0 * np.outer(h[l:r_top, k:r_end] @ v, v)
            if k + 1 < p:
                x = h[k + 1, k]
                y = h[k + 2, k] if k + 2 <= p else 0.0
                z = h[k + 3, k] if k + 3 <= p else 0.0
    if len(eigs) < n:
        for i in range(p + 1):
            eigs.append(complex(h[i, i]))
    return np.array(eigs, dtype=np.complex128)


def eigvals(a: Any):
    """Eigenvalues backed by SynOP Rust `synop.linalg.eigh` + `synop.analysis.vector_norm` Francis QR."""
    arr = _to_np(a)
    batch_shape = arr.shape[:-2]
    n = arr.shape[-1]
    flat = arr.astype(np.float64, copy=False).reshape(-1, n, n)
    out = np.empty((flat.shape[0], n), dtype=np.complex128)
    for bi in range(flat.shape[0]):
        out[bi] = _francis_qr_eigvals_2d(flat[bi])
    dt = np.complex64 if arr.dtype == np.float32 else np.complex128
    return _from_np(out.reshape(batch_shape + (n,)).astype(dt, copy=False), device=_tensor_device(a))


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
