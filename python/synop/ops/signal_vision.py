"""Signal windows, N-D FFT, vision pooling/unfold/fold, pixel shuffle, and 1D/3D transposed conv."""

from __future__ import annotations

import math
from typing import Any, Sequence, Tuple, Union
from synop import _nd as _syn

from synop._core import Tensor, compute as _compute
from synop.ops._common import _from_np, _tensor_device, _to_np, _wrap_like


def _pair(v: Union[int, Sequence[int]]) -> Tuple[int, int]:
    return (int(v), int(v)) if isinstance(v, (int, _syn.integer)) else (int(v[0]), int(v[1]))


def _triple(v: Union[int, Sequence[int]]) -> Tuple[int, int, int]:
    return (int(v), int(v), int(v)) if isinstance(v, (int, _syn.integer)) else (int(v[0]), int(v[1]), int(v[2]))


def hann_window(window_length: int, periodic: bool = True, device: str = "cpu"):
    n = int(window_length)
    if n <= 1:
        return _from_np(_syn.ones((n,), dtype=_syn.float32), device=device)
    if periodic:
        try:
            vals = _compute.make_window("hann", n)
            return vals.to(device) if isinstance(vals, Tensor) else Tensor.from_list(list(vals), [n], device=device)
        except Exception:
            pass
    denom = float(n) if periodic else float(n - 1)
    k = _syn.arange(n, dtype=_syn.float64)
    w = 0.5 - 0.5 * _syn.cos(2.0 * _syn.pi * k / denom)
    return _from_np(w.astype(_syn.float32), device=device)


def hamming_window(
    window_length: int,
    periodic: bool = True,
    alpha: float = 0.54,
    beta: float = 0.46,
    device: str = "cpu",
):
    n = int(window_length)
    if n <= 1:
        return _from_np(_syn.ones((n,), dtype=_syn.float32), device=device)
    if periodic and abs(alpha - 0.54) < 1e-7 and abs(beta - 0.46) < 1e-7:
        try:
            vals = _compute.make_window("hamming", n)
            return vals.to(device) if isinstance(vals, Tensor) else Tensor.from_list(list(vals), [n], device=device)
        except Exception:
            pass
    denom = float(n) if periodic else float(n - 1)
    k = _syn.arange(n, dtype=_syn.float64)
    w = alpha - beta * _syn.cos(2.0 * _syn.pi * k / denom)
    return _from_np(w.astype(_syn.float32), device=device)


def kaiser_window(window_length: int, periodic: bool = True, beta: float = 12.0, device: str = "cpu"):
    n = int(window_length)
    if n <= 1:
        return _from_np(_syn.ones((n,), dtype=_syn.float32), device=device)
    w = _syn.kaiser(n + 1, float(beta))[:n] if periodic else _syn.kaiser(n, float(beta))
    return _from_np(w.astype(_syn.float32), device=device)


def fftn(x: Any, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None):
    arr = _to_np(x)
    out = _syn.fft.fftn(arr, s=s, axes=dim, norm=norm)
    dt = _syn.complex64 if arr.dtype in (_syn.float32, _syn.complex64) else _syn.complex128
    return _from_np(out.astype(dt, copy=False), device=_tensor_device(x))


def ifftn(x: Any, s: Sequence[int] | None = None, dim: Sequence[int] | None = None, norm: str | None = None):
    arr = _to_np(x)
    out = _syn.fft.ifftn(arr, s=s, axes=dim, norm=norm)
    dt = _syn.complex64 if arr.dtype in (_syn.float32, _syn.complex64) else _syn.complex128
    return _from_np(out.astype(dt, copy=False), device=_tensor_device(x))


def fftshift(x: Any, dim: int | Sequence[int] | None = None):
    arr = _to_np(x)
    return _wrap_like(_syn.fft.fftshift(arr, axes=dim), x)


def unfold(
    x: Any,
    kernel_size: Union[int, Sequence[int]],
    dilation: Union[int, Sequence[int]] = 1,
    padding: Union[int, Sequence[int]] = 0,
    stride: Union[int, Sequence[int]] = 1,
):
    """2D im2col matching `torch.nn.functional.unfold`: `[N, C, H, W] -> [N, C*kH*kW, L]`."""
    arr = _to_np(x)
    n, c, h, w = arr.shape
    kh, kw = _pair(kernel_size)
    dh, dw = _pair(dilation)
    ph, pw = _pair(padding)
    sh, sw = _pair(stride)
    if ph > 0 or pw > 0:
        arr = _syn.pad(arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    _, _, hp, wp = arr.shape
    oh = (hp - dh * (kh - 1) - 1) // sh + 1
    ow = (wp - dw * (kw - 1) - 1) // sw + 1
    cols = _syn.empty((n, c, kh, kw, oh, ow), dtype=arr.dtype)
    for i in range(kh):
        i_max = i * dh + sh * oh
        for j in range(kw):
            j_max = j * dw + sw * ow
            cols[:, :, i, j, :, :] = arr[:, :, i * dh : i_max : sh, j * dw : j_max : sw]
    out = cols.reshape(n, c * kh * kw, oh * ow)
    return _wrap_like(out, x)


def fold(
    x: Any,
    output_size: Union[int, Sequence[int]],
    kernel_size: Union[int, Sequence[int]],
    dilation: Union[int, Sequence[int]] = 1,
    padding: Union[int, Sequence[int]] = 0,
    stride: Union[int, Sequence[int]] = 1,
):
    """2D col2im matching `torch.nn.functional.fold`: `[N, C*kH*kW, L] -> [N, C, oH, oW]`."""
    arr = _to_np(x)
    n, c_k, _ = arr.shape
    oh_img, ow_img = _pair(output_size)
    kh, kw = _pair(kernel_size)
    dh, dw = _pair(dilation)
    ph, pw = _pair(padding)
    sh, sw = _pair(stride)
    c = c_k // (kh * kw)
    hp, wp = oh_img + 2 * ph, ow_img + 2 * pw
    oh = (hp - dh * (kh - 1) - 1) // sh + 1
    ow = (wp - dw * (kw - 1) - 1) // sw + 1
    cols = arr.reshape(n, c, kh, kw, oh, ow)
    out = _syn.zeros((n, c, hp, wp), dtype=arr.dtype)
    for i in range(kh):
        i_max = i * dh + sh * oh
        for j in range(kw):
            j_max = j * dw + sw * ow
            out[:, :, i * dh : i_max : sh, j * dw : j_max : sw] += cols[:, :, i, j, :, :]
    if ph > 0 or pw > 0:
        out = out[:, :, ph : hp - ph, pw : wp - pw]
    return _wrap_like(out, x)


im2col = unfold
col2im = fold


def adaptive_avg_pool(x: Any, output_size: Union[int, Sequence[int]]):
    """Adaptive average pooling supporting 1D (`[N,C,L]`) and 2D (`[N,C,H,W]`)."""
    arr = _to_np(x, dtype=_syn.float32)
    if arr.ndim == 3:
        n, c, l = arr.shape
        ol = int(output_size) if isinstance(output_size, (int, _syn.integer)) else int(output_size[0])
        out = _syn.empty((n, c, ol), dtype=_syn.float32)
        for i in range(ol):
            s = (i * l) // ol
            e = ((i + 1) * l + ol - 1) // ol
            out[:, :, i] = arr[:, :, s:e].mean(axis=-1)
        return _wrap_like(out, x)
    n, c, h, w = arr.shape
    oh, ow = _pair(output_size)
    out = _syn.empty((n, c, oh, ow), dtype=_syn.float32)
    for i in range(oh):
        hs = (i * h) // oh
        he = ((i + 1) * h + oh - 1) // oh
        for j in range(ow):
            ws = (j * w) // ow
            we = ((j + 1) * w + ow - 1) // ow
            out[:, :, i, j] = arr[:, :, hs:he, ws:we].mean(axis=(-2, -1))
    return _wrap_like(out, x)


def adaptive_max_pool(x: Any, output_size: Union[int, Sequence[int]], return_indices: bool = False):
    """Adaptive max pooling supporting 1D (`[N,C,L]`) and 2D (`[N,C,H,W]`)."""
    arr = _to_np(x, dtype=_syn.float32)
    dev = _tensor_device(x)
    if arr.ndim == 3:
        n, c, l = arr.shape
        ol = int(output_size) if isinstance(output_size, (int, _syn.integer)) else int(output_size[0])
        out = _syn.empty((n, c, ol), dtype=_syn.float32)
        idx = _syn.empty((n, c, ol), dtype=_syn.int64)
        for i in range(ol):
            s = (i * l) // ol
            e = ((i + 1) * l + ol - 1) // ol
            sl = arr[:, :, s:e]
            am = _syn.argmax(sl, axis=-1)
            out[:, :, i] = _syn.take_along_axis(sl, am[..., None], axis=-1)[..., 0]
            idx[:, :, i] = s + am
        return (_from_np(out, dev), _from_np(idx, dev)) if return_indices else _from_np(out, dev)
    n, c, h, w = arr.shape
    oh, ow = _pair(output_size)
    out = _syn.empty((n, c, oh, ow), dtype=_syn.float32)
    idx = _syn.empty((n, c, oh, ow), dtype=_syn.int64)
    for i in range(oh):
        hs = (i * h) // oh
        he = ((i + 1) * h + oh - 1) // oh
        for j in range(ow):
            ws = (j * w) // ow
            we = ((j + 1) * w + ow - 1) // ow
            win = arr[:, :, hs:he, ws:we].reshape(n, c, -1)
            am = _syn.argmax(win, axis=-1)
            out[:, :, i, j] = _syn.take_along_axis(win, am[..., None], axis=-1)[..., 0]
            rh = hs + am // (we - ws)
            rw = ws + am % (we - ws)
            idx[:, :, i, j] = rh * w + rw
    return (_from_np(out, dev), _from_np(idx, dev)) if return_indices else _from_np(out, dev)


def max_unpool(
    x: Any,
    indices: Any,
    kernel_size: Union[int, Sequence[int]],
    stride: Union[int, Sequence[int]] | None = None,
    padding: Union[int, Sequence[int]] = 0,
    output_size: Sequence[int] | None = None,
):
    """2D max unpooling matching `torch.nn.functional.max_unpool2d`."""
    arr = _to_np(x)
    idx = _to_np(indices, dtype=_syn.int64)
    n, c, h, w = arr.shape
    kh, kw = _pair(kernel_size)
    sh, sw = _pair(kernel_size if stride is None else stride)
    ph, pw = _pair(padding)
    if output_size is not None:
        oh, ow = int(output_size[-2]), int(output_size[-1])
    else:
        oh = (h - 1) * sh - 2 * ph + kh
        ow = (w - 1) * sw - 2 * pw + kw
    out = _syn.zeros((n, c, oh * ow), dtype=arr.dtype)
    flat_v = arr.reshape(n, c, -1)
    flat_i = idx.reshape(n, c, -1)
    for ni in range(n):
        for ci in range(c):
            out[ni, ci, flat_i[ni, ci]] = flat_v[ni, ci]
    return _wrap_like(out.reshape(n, c, oh, ow), x)


def fractional_max_pool(
    x: Any,
    kernel_size: Union[int, Sequence[int]],
    output_size: Union[int, Sequence[int]],
    return_indices: bool = False,
):
    """2D fractional max pooling (deterministic pseudorandom-grid compatible)."""
    arr = _to_np(x, dtype=_syn.float32)
    dev = _tensor_device(x)
    n, c, h, w = arr.shape
    kh, kw = _pair(kernel_size)
    oh, ow = _pair(output_size)
    out = _syn.empty((n, c, oh, ow), dtype=_syn.float32)
    idx = _syn.empty((n, c, oh, ow), dtype=_syn.int64)
    alpha_h = (h - kh) / max(oh - 1, 1)
    alpha_w = (w - kw) / max(ow - 1, 1)
    for i in range(oh):
        hs = min(int(math.floor(i * alpha_h)), h - kh)
        for j in range(ow):
            ws = min(int(math.floor(j * alpha_w)), w - kw)
            win = arr[:, :, hs : hs + kh, ws : ws + kw].reshape(n, c, -1)
            am = _syn.argmax(win, axis=-1)
            out[:, :, i, j] = _syn.take_along_axis(win, am[..., None], axis=-1)[..., 0]
            idx[:, :, i, j] = (hs + am // kw) * w + (ws + am % kw)
    return (_from_np(out, dev), _from_np(idx, dev)) if return_indices else _from_np(out, dev)


def pixel_shuffle(x: Any, upscale_factor: int):
    arr = _to_np(x)
    r = int(upscale_factor)
    n, c, h, w = arr.shape
    c_out = c // (r * r)
    out = arr.reshape(n, c_out, r, r, h, w).transpose(0, 1, 4, 2, 5, 3).reshape(n, c_out, h * r, w * r)
    return _wrap_like(out, x)


def pixel_unshuffle(x: Any, downscale_factor: int):
    arr = _to_np(x)
    r = int(downscale_factor)
    n, c, h, w = arr.shape
    ho, wo = h // r, w // r
    out = arr.reshape(n, c, ho, r, wo, r).transpose(0, 1, 3, 5, 2, 4).reshape(n, c * r * r, ho, wo)
    return _wrap_like(out, x)


def affine_grid(theta: Any, size: Sequence[int], align_corners: bool = False):
    """2D affine sampling grid matching `torch.nn.functional.affine_grid` (`[N,2,3] -> [N,H,W,2]`)."""
    th = _to_np(theta, dtype=_syn.float32)
    n, _, h, w = [int(s) for s in size]
    if align_corners:
        ys = _syn.linspace(-1.0, 1.0, h, dtype=_syn.float32) if h > 1 else _syn.zeros((1,), dtype=_syn.float32)
        xs = _syn.linspace(-1.0, 1.0, w, dtype=_syn.float32) if w > 1 else _syn.zeros((1,), dtype=_syn.float32)
    else:
        ys = _syn.linspace(-1.0 + 1.0 / h, 1.0 - 1.0 / h, h, dtype=_syn.float32)
        xs = _syn.linspace(-1.0 + 1.0 / w, 1.0 - 1.0 / w, w, dtype=_syn.float32)
    gy, gx = _syn.meshgrid(ys, xs, indexing="ij")
    ones = _syn.ones_like(gx)
    base = _syn.stack([gx, gy, ones], axis=-1).reshape(h * w, 3)  # [HW, 3]
    # theta: [N, 2, 3] -> grid: [N, HW, 2]
    grid = _syn.einsum("ij,nkj->nik", base, th).reshape(n, h, w, 2)
    return _wrap_like(grid.astype(_syn.float32, copy=False), theta)


def conv_transpose1d(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    stride: int = 1,
    padding: int = 0,
    output_padding: int = 0,
    groups: int = 1,
    dilation: int = 1,
):
    a = _to_np(x, dtype=_syn.float32)
    w = _to_np(weight, dtype=_syn.float32)
    n, cin, l_in = a.shape
    _, cout_g, k = w.shape
    cout = cout_g * groups
    cin_g = cin // groups
    l_out = (l_in - 1) * stride - 2 * padding + dilation * (k - 1) + output_padding + 1
    out = _syn.zeros((n, cout, l_out), dtype=_syn.float32)
    for g in range(groups):
        ag = a[:, g * cin_g : (g + 1) * cin_g, :]
        wg = w[g * cin_g : (g + 1) * cin_g, :, :]  # [cin_g, cout_g, k]
        for ki in range(k):
            # Contribution for all l_in positions at once
            pos = _syn.arange(l_in) * stride - padding + ki * dilation
            valid = (pos >= 0) & (pos < l_out)
            if not _syn.any(valid):
                continue
            contrib = _syn.einsum("ncl,co->nol", ag[:, :, valid], wg[:, :, ki])
            out[:, g * cout_g : (g + 1) * cout_g, pos[valid]] += contrib
    if bias is not None:
        out += _to_np(bias, dtype=_syn.float32).reshape(1, cout, 1)
    return _wrap_like(out, x)


def conv_transpose3d(
    x: Any,
    weight: Any,
    bias: Any | None = None,
    stride: Union[int, Sequence[int]] = 1,
    padding: Union[int, Sequence[int]] = 0,
    output_padding: Union[int, Sequence[int]] = 0,
    groups: int = 1,
    dilation: Union[int, Sequence[int]] = 1,
):
    a = _to_np(x, dtype=_syn.float32)
    w = _to_np(weight, dtype=_syn.float32)
    n, cin, d_in, h_in, w_in = a.shape
    _, cout_g, kd, kh, kw = w.shape
    sd, sh, sw = _triple(stride)
    pd, ph, pw = _triple(padding)
    opd, oph, opw = _triple(output_padding)
    dd, dh, dw = _triple(dilation)
    cout = cout_g * groups
    cin_g = cin // groups
    d_out = (d_in - 1) * sd - 2 * pd + dd * (kd - 1) + opd + 1
    h_out = (h_in - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
    w_out = (w_in - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
    out = _syn.zeros((n, cout, d_out, h_out, w_out), dtype=_syn.float32)
    for g in range(groups):
        ag = a[:, g * cin_g : (g + 1) * cin_g]
        wg = w[g * cin_g : (g + 1) * cin_g]
        for id_k in range(kd):
            p_d = _syn.arange(d_in) * sd - pd + id_k * dd
            vd = (p_d >= 0) & (p_d < d_out)
            if not _syn.any(vd):
                continue
            for ih_k in range(kh):
                p_h = _syn.arange(h_in) * sh - ph + ih_k * dh
                vh = (p_h >= 0) & (p_h < h_out)
                if not _syn.any(vh):
                    continue
                for iw_k in range(kw):
                    p_w = _syn.arange(w_in) * sw - pw + iw_k * dw
                    vw = (p_w >= 0) & (p_w < w_out)
                    if not _syn.any(vw):
                        continue
                    sub = ag[:, :, vd][:, :, :, vh][:, :, :, :, vw]
                    contrib = _syn.einsum("ncdhw,co->nodhw", sub, wg[:, :, id_k, ih_k, iw_k])
                    out[
                        _syn.ix_(
                            _syn.arange(n),
                            _syn.arange(g * cout_g, (g + 1) * cout_g),
                            p_d[vd],
                            p_h[vh],
                            p_w[vw],
                        )
                    ] += contrib
    if bias is not None:
        out += _to_np(bias, dtype=_syn.float32).reshape(1, cout, 1, 1, 1)
    return _wrap_like(out, x)


__all__ = [
    "hann_window",
    "hamming_window",
    "kaiser_window",
    "fftn",
    "ifftn",
    "fftshift",
    "unfold",
    "fold",
    "im2col",
    "col2im",
    "adaptive_avg_pool",
    "adaptive_max_pool",
    "max_unpool",
    "fractional_max_pool",
    "pixel_shuffle",
    "pixel_unshuffle",
    "affine_grid",
    "conv_transpose1d",
    "conv_transpose3d",
]
