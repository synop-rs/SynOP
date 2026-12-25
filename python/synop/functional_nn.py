"""Complete PyTorch-compatible `torch.nn.functional` non-loss operators (51 functions)."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple, Union
from synop import _core, _nd as _syn

from synop._core import Tensor, autograd as _ag, compute as _compute
from synop.engine import get_active_engine
from synop.ops._common import _from_np, _normalize_dim, _tensor_device, _to_np, _wrap_like
from synop.ops.signal_vision import (
    adaptive_avg_pool,
    adaptive_max_pool,
    affine_grid,
    conv_transpose1d,
    conv_transpose3d,
    fold,
    pixel_shuffle,
    pixel_unshuffle,
    unfold,
)


def _pool_nd(arr: _syn.ndarray, kernel_size, stride, padding, mode: str, nd: int) -> _syn.ndarray:
    ks = (kernel_size,) * nd if isinstance(kernel_size, int) else tuple(kernel_size)
    st = ks if stride is None else ((stride,) * nd if isinstance(stride, int) else tuple(stride))
    pd = (padding,) * nd if isinstance(padding, int) else tuple(padding)
    if any(p > 0 for p in pd):
        pad_val = -_syn.inf if mode == "max" else 0.0
        pad_width = [(0, 0), (0, 0)] + [(p, p) for p in pd]
        arr = _syn.pad(arr, pad_width, mode="constant", constant_values=pad_val)
    n, c = arr.shape[:2]
    sp = arr.shape[2:]
    out_sp = tuple((sp[i] - ks[i]) // st[i] + 1 for i in range(nd))
    out = _syn.empty((n, c) + out_sp, dtype=arr.dtype)
    if nd == 1:
        for i in range(out_sp[0]):
            sl = arr[:, :, i * st[0] : i * st[0] + ks[0]]
            out[:, :, i] = sl.max(axis=-1) if mode == "max" else sl.mean(axis=-1)
    elif nd == 3:
        for d in range(out_sp[0]):
            for h in range(out_sp[1]):
                for w in range(out_sp[2]):
                    sl = arr[:, :, d * st[0] : d * st[0] + ks[0], h * st[1] : h * st[1] + ks[1], w * st[2] : w * st[2] + ks[2]]
                    out[:, :, d, h, w] = sl.max(axis=(2, 3, 4)) if mode == "max" else sl.mean(axis=(2, 3, 4))
    return out

_TrackedTensor = _ag.TrackedTensor


# ---------------------------------------------------------------------------
# 1. Linear, Embedding, One-Hot, SDPA
# ---------------------------------------------------------------------------


def linear(input: Any, weight: Any, bias: Any = None):
    if isinstance(input, _TrackedTensor):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        w_t = weight if isinstance(weight, _TrackedTensor) else tape.leaf(weight, requires_grad=False)
        out = tape.matmul(input, w_t, True)
        if bias is not None:
            b_t = bias if isinstance(bias, _TrackedTensor) else tape.leaf(bias, requires_grad=False)
            out = tape.add_bias(out, b_t, len(out.tensor().shape) - 1)
        return out
    if isinstance(input, Tensor) and isinstance(weight, Tensor) and len(input.shape) >= 2 and len(weight.shape) == 2:
        if bias is None or isinstance(bias, Tensor):
            try:
                return _compute.matmul_epilogue(input, weight, True, bias, "none")
            except Exception:
                pass
    x = _to_np(input, dtype=_syn.float64)
    w = _to_np(weight, dtype=_syn.float64)
    out = x @ w.T
    if bias is not None:
        out = out + _to_np(bias, dtype=_syn.float64)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def embedding(input: Any, weight: Any, padding_idx: Optional[int] = None):
    idx = _to_np(input).astype(_syn.int64)
    w = _to_np(weight)
    return _wrap_like(w[idx], weight)


def one_hot(tensor: Any, num_classes: int = -1):
    idx = _to_np(tensor).astype(_syn.int64)
    nc = int(num_classes) if num_classes > 0 else int(idx.max()) + 1
    out = _syn.eye(nc, dtype=_syn.int64)[idx]
    return _from_np(out, device=_tensor_device(tensor))


def scaled_dot_product_attention(
    query: Any,
    key: Any,
    value: Any,
    attn_mask: Any = None,
    dropout_p: float = 0.0,
    is_causal: bool = False,
    scale: Optional[float] = None,
):
    if isinstance(query, _TrackedTensor) and attn_mask is None and dropout_p == 0.0 and scale is None:
        tape = get_active_engine().ensure_tape()
        k_t = key if isinstance(key, _TrackedTensor) else tape.leaf(key, requires_grad=False)
        v_t = value if isinstance(value, _TrackedTensor) else tape.leaf(value, requires_grad=False)
        return tape.sdpa(query, k_t, v_t, bool(is_causal))
    if isinstance(query, Tensor) and isinstance(key, Tensor) and isinstance(value, Tensor) and attn_mask is None and dropout_p == 0.0 and scale is None and query.dim() == 4:
        out, _ = _compute.sdpa(query, key, value, bool(is_causal))
        return out
    q = _to_np(query, dtype=_syn.float64)
    k = _to_np(key, dtype=_syn.float64)
    v = _to_np(value, dtype=_syn.float64)
    d = q.shape[-1]
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = _syn.matmul(q, _syn.swapaxes(k, -1, -2)) * sc
    if is_causal:
        tq, tk = q.shape[-2], k.shape[-2]
        mask = _syn.triu(_syn.ones((tq, tk), dtype=bool), k=1)
        scores = _syn.where(mask, -1e9, scores)
    if attn_mask is not None:
        m = _to_np(attn_mask)
        if m.dtype == _syn.bool_:
            scores = _syn.where(m, scores, -1e9)
        else:
            scores = scores + m.astype(_syn.float64)
    scores -= _syn.max(scores, axis=-1, keepdims=True)
    w = _syn.exp(scores)
    w /= _syn.sum(w, axis=-1, keepdims=True)
    out = _syn.matmul(w, v)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(query))


# ---------------------------------------------------------------------------
# 2. Convolutions (1D / 2D / 3D + Transpose 1D / 2D / 3D)
# ---------------------------------------------------------------------------


def conv1d(input: Any, weight: Any, bias: Any = None, stride: int = 1, padding: int = 0, dilation: int = 1, groups: int = 1):
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        w_t = weight if isinstance(weight, _TrackedTensor) else tape.leaf(weight, requires_grad=False)
        b_t = None if bias is None else (bias if isinstance(bias, _TrackedTensor) else tape.leaf(bias, requires_grad=False))
        return tape.conv1d(input, w_t, b_t, int(stride), int(padding), int(dilation), int(groups))
    if isinstance(input, Tensor) and isinstance(weight, Tensor) and (bias is None or isinstance(bias, Tensor)):
        return _compute.conv1d(input, weight, bias, int(stride), int(padding), int(dilation), int(groups))
    x = _to_np(input, dtype=_syn.float64)
    w = _to_np(weight, dtype=_syn.float64)
    n, ci, l = x.shape
    co, ci_g, k = w.shape
    s, p, d = int(stride), int(padding), int(dilation)
    if p > 0:
        x = _syn.pad(x, ((0, 0), (0, 0), (p, p)), mode="constant")
    ol = (x.shape[2] - d * (k - 1) - 1) // s + 1
    out = _syn.zeros((n, co, ol), dtype=_syn.float64)
    co_g = co // groups
    for g in range(groups):
        xg = x[:, g * ci_g : (g + 1) * ci_g, :]
        wg = w[g * co_g : (g + 1) * co_g]
        for o in range(ol):
            patch = xg[:, :, o * s : o * s + k * d : d]  # [N, ci_g, k]
            out[:, g * co_g : (g + 1) * co_g, o] = _syn.einsum("nck,ock->no", patch, wg)
    if bias is not None:
        out += _to_np(bias, dtype=_syn.float64)[None, :, None]
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def conv2d(input: Any, weight: Any, bias: Any = None, stride: Any = 1, padding: Any = 0, dilation: Any = 1, groups: int = 1):
    st = [int(stride), int(stride)] if isinstance(stride, int) else [int(stride[0]), int(stride[1])]
    pd = [int(padding), int(padding)] if isinstance(padding, int) else [int(padding[0]), int(padding[1])]
    dl = [int(dilation), int(dilation)] if isinstance(dilation, int) else [int(dilation[0]), int(dilation[1])]
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        w_t = weight if isinstance(weight, _TrackedTensor) else tape.leaf(weight, requires_grad=False)
        b_t = None if bias is None else (bias if isinstance(bias, _TrackedTensor) else tape.leaf(bias, requires_grad=False))
        return tape.conv2d(input, w_t, b_t, st, pd, dl, int(groups))
    if isinstance(input, Tensor) and isinstance(weight, Tensor) and (bias is None or isinstance(bias, Tensor)):
        return _compute.conv2d(input, weight, bias, st, pd, dl, int(groups))
    x = _to_np(input, dtype=_syn.float64)
    w = _to_np(weight, dtype=_syn.float64)
    n, ci, h, wd = x.shape
    co, ci_g, kh, kw = w.shape
    sh, sw = (stride, stride) if isinstance(stride, int) else tuple(stride)
    ph, pw = (padding, padding) if isinstance(padding, int) else tuple(padding)
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    if ph > 0 or pw > 0:
        x = _syn.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    oh = (x.shape[2] - dh * (kh - 1) - 1) // sh + 1
    ow = (x.shape[3] - dw * (kw - 1) - 1) // sw + 1
    out = _syn.zeros((n, co, oh, ow), dtype=_syn.float64)
    co_g = co // groups
    for g in range(groups):
        xg = x[:, g * ci_g : (g + 1) * ci_g]
        wg = w[g * co_g : (g + 1) * co_g]
        for i in range(oh):
            for j in range(ow):
                patch = xg[:, :, i * sh : i * sh + kh * dh : dh, j * sw : j * sw + kw * dw : dw]
                out[:, g * co_g : (g + 1) * co_g, i, j] = _syn.einsum("nchw,ochw->no", patch, wg)
    if bias is not None:
        out += _to_np(bias, dtype=_syn.float64)[None, :, None, None]
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def conv3d(input: Any, weight: Any, bias: Any = None, stride: Any = 1, padding: Any = 0, dilation: Any = 1, groups: int = 1):
    sd, sh, sw = (stride,) * 3 if isinstance(stride, int) else tuple(stride)
    pd, ph, pw = (padding,) * 3 if isinstance(padding, int) else tuple(padding)
    dd, dh, dw = (dilation,) * 3 if isinstance(dilation, int) else tuple(dilation)
    if (
        isinstance(input, Tensor)
        and isinstance(weight, Tensor)
        and (bias is None or isinstance(bias, Tensor))
        and groups == 1
        and (dd, dh, dw) == (1, 1, 1)
    ):
        try:
            return _core.conv3d(input, weight, bias, [sd, sh, sw], [pd, ph, pw])
        except Exception:
            pass
    x = _to_np(input, dtype=_syn.float64)
    w = _to_np(weight, dtype=_syn.float64)
    n, ci, d_in, h, wd = x.shape
    co, ci_g, kd, kh, kw = w.shape
    if pd > 0 or ph > 0 or pw > 0:
        x = _syn.pad(x, ((0, 0), (0, 0), (pd, pd), (ph, ph), (pw, pw)), mode="constant")
    od = (x.shape[2] - dd * (kd - 1) - 1) // sd + 1
    oh = (x.shape[3] - dh * (kh - 1) - 1) // sh + 1
    ow = (x.shape[4] - dw * (kw - 1) - 1) // sw + 1
    out = _syn.zeros((n, co, od, oh, ow), dtype=_syn.float64)
    co_g = co // groups
    for g in range(groups):
        xg = x[:, g * ci_g : (g + 1) * ci_g]
        wg = w[g * co_g : (g + 1) * co_g]
        for t in range(od):
            for i in range(oh):
                for j in range(ow):
                    patch = xg[:, :, t * sd : t * sd + kd * dd : dd, i * sh : i * sh + kh * dh : dh, j * sw : j * sw + kw * dw : dw]
                    out[:, g * co_g : (g + 1) * co_g, t, i, j] = _syn.einsum("ncdhw,ocdhw->no", patch, wg)
    if bias is not None:
        out += _to_np(bias, dtype=_syn.float64)[None, :, None, None, None]
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def conv_transpose2d(input: Any, weight: Any, bias: Any = None, stride: Any = 1, padding: Any = 0, output_padding: Any = 0, groups: int = 1, dilation: Any = 1):
    sh, sw = (stride, stride) if isinstance(stride, int) else tuple(stride)
    ph, pw = (padding, padding) if isinstance(padding, int) else tuple(padding)
    oph, opw = (output_padding, output_padding) if isinstance(output_padding, int) else tuple(output_padding)
    dh, dw = (dilation, dilation) if isinstance(dilation, int) else tuple(dilation)
    if (
        isinstance(input, Tensor)
        and isinstance(weight, Tensor)
        and (bias is None or isinstance(bias, Tensor))
        and groups == 1
        and (dh, dw) == (1, 1)
    ):
        try:
            return _core.conv_transpose2d(input, weight, bias, [sh, sw], [ph, pw], [oph, opw])
        except Exception:
            pass
    x = _to_np(input, dtype=_syn.float64)
    w = _to_np(weight, dtype=_syn.float64)
    n, ci, h, wd = x.shape
    _, co_g, kh, kw = w.shape
    co = co_g * groups
    oh = (h - 1) * sh - 2 * ph + dh * (kh - 1) + oph + 1
    ow = (wd - 1) * sw - 2 * pw + dw * (kw - 1) + opw + 1
    out = _syn.zeros((n, co, oh, ow), dtype=_syn.float64)
    ci_g = ci // groups
    for g in range(groups):
        xg = x[:, g * ci_g : (g + 1) * ci_g]
        wg = w[g * ci_g : (g + 1) * ci_g]
        for ih in range(h):
            for iw in range(wd):
                for u in range(kh):
                    oh_i = ih * sh + u * dh - ph
                    if 0 <= oh_i < oh:
                        for v in range(kw):
                            ow_i = iw * sw + v * dw - pw
                            if 0 <= ow_i < ow:
                                out[:, g * co_g : (g + 1) * co_g, oh_i, ow_i] += _syn.einsum("nc,co->no", xg[:, :, ih, iw], wg[:, :, u, v])
    if bias is not None:
        out += _to_np(bias, dtype=_syn.float64)[None, :, None, None]
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


# ---------------------------------------------------------------------------
# 3. Pooling (1D / 2D / 3D + Adaptive)
# ---------------------------------------------------------------------------


def max_pool1d(input: Any, kernel_size: int, stride: Optional[int] = None, padding: int = 0):
    return _wrap_like(_pool_nd(_to_np(input), kernel_size, stride, padding, "max", 1), input)


def max_pool2d(input: Any, kernel_size: Any, stride: Any = None, padding: Any = 0):
    ks = [int(kernel_size), int(kernel_size)] if isinstance(kernel_size, int) else [int(kernel_size[0]), int(kernel_size[1])]
    st = None if stride is None else ([int(stride), int(stride)] if isinstance(stride, int) else [int(stride[0]), int(stride[1])])
    pd = [int(padding), int(padding)] if isinstance(padding, int) else [int(padding[0]), int(padding[1])]
    if isinstance(input, _TrackedTensor):
        return get_active_engine().ensure_tape().max_pool2d(input, ks, st, pd)
    if isinstance(input, Tensor):
        out, _ = _compute.max_pool2d(input, ks, st, pd)
        return out
    arr = _to_np(input)
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
    sh, sw = (kh, kw) if stride is None else ((stride, stride) if isinstance(stride, int) else tuple(stride))
    ph, pw = (padding, padding) if isinstance(padding, int) else tuple(padding)
    if ph > 0 or pw > 0:
        arr = _syn.pad(arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant", constant_values=-_syn.inf)
    n, c, h, w = arr.shape
    oh, ow = (h - kh) // sh + 1, (w - kw) // sw + 1
    out = _syn.empty((n, c, oh, ow), dtype=arr.dtype)
    for i in range(oh):
        for j in range(ow):
            out[:, :, i, j] = arr[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw].max(axis=(2, 3))
    return _wrap_like(out, input)


def max_pool3d(input: Any, kernel_size: Any, stride: Any = None, padding: Any = 0):
    return _wrap_like(_pool_nd(_to_np(input), kernel_size, stride, padding, "max", 3), input)


def avg_pool1d(input: Any, kernel_size: int, stride: Optional[int] = None, padding: int = 0):
    return _wrap_like(_pool_nd(_to_np(input), kernel_size, stride, padding, "avg", 1), input)


def avg_pool2d(input: Any, kernel_size: Any, stride: Any = None, padding: Any = 0):
    ks = [int(kernel_size), int(kernel_size)] if isinstance(kernel_size, int) else [int(kernel_size[0]), int(kernel_size[1])]
    st = None if stride is None else ([int(stride), int(stride)] if isinstance(stride, int) else [int(stride[0]), int(stride[1])])
    pd = [int(padding), int(padding)] if isinstance(padding, int) else [int(padding[0]), int(padding[1])]
    if isinstance(input, _TrackedTensor):
        return get_active_engine().ensure_tape().avg_pool2d(input, ks, st, pd)
    if isinstance(input, Tensor):
        return _compute.avg_pool2d(input, ks, st, pd)
    arr = _to_np(input)
    kh, kw = (kernel_size, kernel_size) if isinstance(kernel_size, int) else tuple(kernel_size)
    sh, sw = (kh, kw) if stride is None else ((stride, stride) if isinstance(stride, int) else tuple(stride))
    ph, pw = (padding, padding) if isinstance(padding, int) else tuple(padding)
    if ph > 0 or pw > 0:
        arr = _syn.pad(arr, ((0, 0), (0, 0), (ph, ph), (pw, pw)), mode="constant")
    n, c, h, w = arr.shape
    oh, ow = (h - kh) // sh + 1, (w - kw) // sw + 1
    out = _syn.empty((n, c, oh, ow), dtype=arr.dtype)
    for i in range(oh):
        for j in range(ow):
            out[:, :, i, j] = arr[:, :, i * sh : i * sh + kh, j * sw : j * sw + kw].mean(axis=(2, 3))
    return _wrap_like(out, input)


def avg_pool3d(input: Any, kernel_size: Any, stride: Any = None, padding: Any = 0):
    return _wrap_like(_pool_nd(_to_np(input), kernel_size, stride, padding, "avg", 3), input)


def adaptive_avg_pool1d(input: Any, output_size: int):
    from synop.nn_layers import AdaptiveAvgPool1d
    return AdaptiveAvgPool1d(output_size)(input)


def adaptive_avg_pool2d(input: Any, output_size: Any):
    oh, ow = (int(output_size), int(output_size)) if isinstance(output_size, int) else (int(output_size[0]), int(output_size[1]))
    if isinstance(input, _TrackedTensor):
        return get_active_engine().ensure_tape().adaptive_avg_pool2d(input, [oh, ow])
    if isinstance(input, Tensor):
        return _compute.adaptive_avg_pool2d(input, [oh, ow])
    return adaptive_avg_pool(input, output_size)


def adaptive_avg_pool3d(input: Any, output_size: Any):
    from synop.nn_layers import AdaptiveAvgPool3d
    return AdaptiveAvgPool3d(output_size)(input)


def adaptive_max_pool2d(input: Any, output_size: Any, return_indices: bool = False):
    return adaptive_max_pool(input, output_size, return_indices=return_indices)


# ---------------------------------------------------------------------------
# 4. Normalization, Dropout, Pad, Interpolate, Grid Sample
# ---------------------------------------------------------------------------


def batch_norm(input: Any, running_mean: Any, running_var: Any, weight: Any = None, bias: Any = None, training: bool = False, momentum: float = 0.1, eps: float = 1e-5):
    arr = _to_np(input, dtype=_syn.float64)
    axes = tuple(i for i in range(arr.ndim) if i != 1)
    shape = [1] * arr.ndim
    shape[1] = arr.shape[1]
    if training:
        mean = arr.mean(axis=axes)
        var = arr.var(axis=axes)
    else:
        mean = _to_np(running_mean, dtype=_syn.float64) if running_mean is not None else arr.mean(axis=axes)
        var = _to_np(running_var, dtype=_syn.float64) if running_var is not None else arr.var(axis=axes)
    out = (arr - mean.reshape(shape)) / _syn.sqrt(var.reshape(shape) + float(eps))
    if weight is not None:
        out = out * _to_np(weight, dtype=_syn.float64).reshape(shape)
    if bias is not None:
        out = out + _to_np(bias, dtype=_syn.float64).reshape(shape)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def layer_norm(input: Any, normalized_shape: Sequence[int], weight: Any = None, bias: Any = None, eps: float = 1e-5):
    ns = (int(normalized_shape),) if isinstance(normalized_shape, int) else tuple(int(s) for s in normalized_shape)
    if isinstance(input, _TrackedTensor) and len(ns) == 1:
        tape = get_active_engine().ensure_tape()
        g_t = tape.leaf(Tensor.ones([ns[0]]), requires_grad=False) if weight is None else (weight if isinstance(weight, _TrackedTensor) else tape.leaf(weight, requires_grad=False))
        b_t = tape.leaf(Tensor.zeros([ns[0]]), requires_grad=False) if bias is None else (bias if isinstance(bias, _TrackedTensor) else tape.leaf(bias, requires_grad=False))
        return tape.layernorm(input, g_t, b_t, float(eps))
    if isinstance(input, Tensor) and len(ns) == 1 and (weight is None or isinstance(weight, Tensor)) and (bias is None or isinstance(bias, Tensor)):
        return _compute.layernorm(input, weight, bias, float(eps))
    arr = _to_np(input, dtype=_syn.float64)
    axes = tuple(range(arr.ndim - len(ns), arr.ndim))
    mean = arr.mean(axis=axes, keepdims=True)
    var = arr.var(axis=axes, keepdims=True)
    out = (arr - mean) / _syn.sqrt(var + float(eps))
    if weight is not None:
        out = out * _to_np(weight, dtype=_syn.float64)
    if bias is not None:
        out = out + _to_np(bias, dtype=_syn.float64)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def group_norm(input: Any, num_groups: int, weight: Any = None, bias: Any = None, eps: float = 1e-5):
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        c = int(input.tensor().shape[1])
        g_t = tape.leaf(Tensor.ones([c]), requires_grad=False) if weight is None else (weight if isinstance(weight, _TrackedTensor) else tape.leaf(weight, requires_grad=False))
        b_t = tape.leaf(Tensor.zeros([c]), requires_grad=False) if bias is None else (bias if isinstance(bias, _TrackedTensor) else tape.leaf(bias, requires_grad=False))
        return tape.groupnorm(input, g_t, b_t, int(num_groups), float(eps))
    if isinstance(input, Tensor) and (weight is None or isinstance(weight, Tensor)) and (bias is None or isinstance(bias, Tensor)):
        c = int(input.shape[1])
        g_t = Tensor.ones([c], device=input.device) if weight is None else weight
        b_t = Tensor.zeros([c], device=input.device) if bias is None else bias
        return _compute.groupnorm(input, g_t, b_t, int(num_groups), float(eps))
    arr = _to_np(input, dtype=_syn.float64)
    n, c = arr.shape[:2]
    g = int(num_groups)
    reshaped = arr.reshape(n, g, c // g, -1)
    mean = reshaped.mean(axis=(2, 3), keepdims=True)
    var = reshaped.var(axis=(2, 3), keepdims=True)
    out = ((reshaped - mean) / _syn.sqrt(var + float(eps))).reshape(arr.shape)
    shape = [1] * arr.ndim
    shape[1] = c
    if weight is not None:
        out = out * _to_np(weight, dtype=_syn.float64).reshape(shape)
    if bias is not None:
        out = out + _to_np(bias, dtype=_syn.float64).reshape(shape)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def instance_norm(input: Any, running_mean: Any = None, running_var: Any = None, weight: Any = None, bias: Any = None, use_input_stats: bool = True, momentum: float = 0.1, eps: float = 1e-5):
    arr = _to_np(input, dtype=_syn.float64)
    axes = tuple(range(2, arr.ndim))
    mean = arr.mean(axis=axes, keepdims=True)
    var = arr.var(axis=axes, keepdims=True)
    out = (arr - mean) / _syn.sqrt(var + float(eps))
    shape = [1] * arr.ndim
    shape[1] = arr.shape[1]
    if weight is not None:
        out = out * _to_np(weight, dtype=_syn.float64).reshape(shape)
    if bias is not None:
        out = out + _to_np(bias, dtype=_syn.float64).reshape(shape)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def rms_norm(input: Any, normalized_shape: Sequence[int], weight: Any = None, eps: Optional[float] = None):
    e = float(eps) if eps is not None else float(_syn.finfo(_syn.float32).eps)
    ns = (int(normalized_shape),) if isinstance(normalized_shape, int) else tuple(int(s) for s in normalized_shape)
    if len(ns) == 1 and weight is not None:
        if isinstance(input, _TrackedTensor):
            tape = get_active_engine().ensure_tape()
            w_t = weight if isinstance(weight, _TrackedTensor) else tape.leaf(weight, requires_grad=False)
            return tape.rmsnorm(input, w_t, e)
        if isinstance(input, Tensor):
            return _compute.rmsnorm(input, weight.to(input.device) if isinstance(weight, Tensor) else _from_np(_to_np(weight, dtype=_syn.float32), device=_tensor_device(input)), e)
    arr = _to_np(input, dtype=_syn.float64)
    axes = tuple(range(arr.ndim - len(ns), arr.ndim))
    out = arr / _syn.sqrt(_syn.mean(arr * arr, axis=axes, keepdims=True) + e)
    if weight is not None:
        out = out * _to_np(weight, dtype=_syn.float64)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def normalize(input: Any, p: float = 2.0, dim: int = 1, eps: float = 1e-12):
    arr = _to_np(input, dtype=_syn.float64)
    d = _normalize_dim(dim, arr.ndim)
    denom = _syn.maximum(_syn.sum(_syn.abs(arr) ** float(p), axis=d, keepdims=True) ** (1.0 / float(p)), float(eps))
    return _from_np((arr / denom).astype(_syn.float32), device=_tensor_device(input))


def dropout(input: Any, p: float = 0.5, training: bool = True, inplace: bool = False):
    if not training or p <= 0.0:
        return input
    if isinstance(input, _TrackedTensor):
        return get_active_engine().ensure_tape().dropout(input, float(p), int(_syn.random.default_rng().integers(0, 2**31)))
    arr = _to_np(input, dtype=_syn.float32)
    keep = 1.0 - float(p)
    mask = (_syn.random.default_rng().random(arr.shape) < keep).astype(_syn.float32) / max(keep, 1e-12)
    return _wrap_like(arr * mask, input)


def pad(input: Any, pad: Sequence[int], mode: str = "constant", value: Optional[float] = None):
    if isinstance(input, Tensor) and mode == "constant":
        try:
            return _core.pad(input, [int(p) for p in pad], 0.0 if value is None else float(value))
        except Exception:
            pass
    arr = _to_np(input)
    pw = [(0, 0)] * arr.ndim
    n_pairs = len(pad) // 2
    for i in range(n_pairs):
        pw[arr.ndim - 1 - i] = (int(pad[2 * i]), int(pad[2 * i + 1]))
    if mode == "constant":
        return _wrap_like(_syn.pad(arr, pw, mode="constant", constant_values=0.0 if value is None else float(value)), input)
    if mode == "reflect":
        return _wrap_like(_syn.pad(arr, pw, mode="reflect"), input)
    if mode == "replicate":
        return _wrap_like(_syn.pad(arr, pw, mode="edge"), input)
    if mode == "circular":
        return _wrap_like(_syn.pad(arr, pw, mode="wrap"), input)
    raise ValueError(f"Unsupported pad mode: {mode}")


def interpolate(input: Any, size: Any = None, scale_factor: Any = None, mode: str = "nearest", align_corners: Optional[bool] = None):
    if isinstance(input, Tensor) and len(input.shape) == 4 and mode in ("nearest", "bilinear"):
        _, _, h, w = [int(d) for d in input.shape]
        if size is not None:
            oh, ow = (int(size), int(size)) if isinstance(size, int) else (int(size[0]), int(size[1]))
        else:
            sf = (float(scale_factor), float(scale_factor)) if isinstance(scale_factor, (int, float)) else (float(scale_factor[0]), float(scale_factor[1]))
            oh, ow = int(h * sf[0]), int(w * sf[1])
        try:
            return _compute.interpolate_2d(input, [oh, ow], mode, bool(align_corners) if align_corners is not None else False)
        except Exception:
            pass
    arr = _to_np(input, dtype=_syn.float64)
    n, c, h, w = arr.shape
    if size is not None:
        oh, ow = (size, size) if isinstance(size, int) else tuple(size)
    else:
        sf = (scale_factor, scale_factor) if isinstance(scale_factor, (int, float)) else tuple(scale_factor)
        oh, ow = int(h * sf[0]), int(w * sf[1])
    if mode == "nearest":
        yi = _syn.minimum((_syn.arange(oh) * h) // oh, h - 1)
        xi = _syn.minimum((_syn.arange(ow) * w) // ow, w - 1)
        out = arr[:, :, yi[:, None], xi[None, :]]
    elif mode == "bilinear":
        ac = bool(align_corners) if align_corners is not None else False
        if ac and oh > 1:
            ys = _syn.linspace(0, h - 1, oh)
        else:
            ys = _syn.clip((_syn.arange(oh) + 0.5) * (h / oh) - 0.5, 0.0, h - 1.0)
        if ac and ow > 1:
            xs = _syn.linspace(0, w - 1, ow)
        else:
            xs = _syn.clip((_syn.arange(ow) + 0.5) * (w / ow) - 0.5, 0.0, w - 1.0)
        y0 = _syn.floor(ys).astype(_syn.int64)
        x0 = _syn.floor(xs).astype(_syn.int64)
        y1 = _syn.minimum(y0 + 1, h - 1)
        x1 = _syn.minimum(x0 + 1, w - 1)
        wy = (ys - y0)[:, None]
        wx = (xs - x0)[None, :]
        out = (
            arr[:, :, y0[:, None], x0[None, :]] * (1 - wy) * (1 - wx)
            + arr[:, :, y0[:, None], x1[None, :]] * (1 - wy) * wx
            + arr[:, :, y1[:, None], x0[None, :]] * wy * (1 - wx)
            + arr[:, :, y1[:, None], x1[None, :]] * wy * wx
        )
    else:
        raise ValueError(f"Unsupported interpolate mode: {mode}")
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def grid_sample(input: Any, grid: Any, mode: str = "bilinear", padding_mode: str = "zeros", align_corners: bool = False):
    if isinstance(input, Tensor) and isinstance(grid, Tensor):
        try:
            return _core.grid_sample(input, grid, mode, padding_mode, bool(align_corners))
        except Exception:
            pass
    x = _to_np(input, dtype=_syn.float64)  # [N, C, H, W]
    g = _to_np(grid, dtype=_syn.float64)   # [N, oH, oW, 2]
    n, c, h, w = x.shape
    oh, ow = g.shape[1], g.shape[2]
    gx, gy = g[..., 0], g[..., 1]
    if align_corners:
        ix = ((gx + 1.0) * 0.5) * (w - 1)
        iy = ((gy + 1.0) * 0.5) * (h - 1)
    else:
        ix = ((gx + 1.0) * w - 1.0) * 0.5
        iy = ((gy + 1.0) * h - 1.0) * 0.5
    out = _syn.zeros((n, c, oh, ow), dtype=_syn.float64)

    def _sample(b, y_i, x_i):
        if padding_mode == "border":
            y_i = _syn.clip(y_i, 0, h - 1)
            x_i = _syn.clip(x_i, 0, w - 1)
            return x[b, :, y_i, x_i]
        valid = (y_i >= 0) & (y_i < h) & (x_i >= 0) & (x_i < w)
        yc = _syn.clip(y_i, 0, h - 1)
        xc = _syn.clip(x_i, 0, w - 1)
        vals = x[b, :, yc, xc]  # [oH, oW, C]
        return _syn.where(valid[..., None], vals, 0.0)

    for b in range(n):
        if mode == "nearest":
            yi = _syn.round(iy[b]).astype(_syn.int64)
            xi = _syn.round(ix[b]).astype(_syn.int64)
            out[b] = _sample(b, yi, xi).transpose(2, 0, 1)
        else:
            x0 = _syn.floor(ix[b]).astype(_syn.int64)
            y0 = _syn.floor(iy[b]).astype(_syn.int64)
            x1, y1 = x0 + 1, y0 + 1
            wx = (ix[b] - x0)[..., None]
            wy = (iy[b] - y0)[..., None]
            v = (
                _sample(b, y0, x0) * (1 - wy) * (1 - wx)
                + _sample(b, y0, x1) * (1 - wy) * wx
                + _sample(b, y1, x0) * wy * (1 - wx)
                + _sample(b, y1, x1) * wy * wx
            )
            out[b] = v.transpose(2, 0, 1)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


# ---------------------------------------------------------------------------
# 5. Functional Activations & Distance (17) — Canonical stateless implementations
# ---------------------------------------------------------------------------


def log_softmax(input: Any, dim: int = -1):
    d_in = int(dim)
    if isinstance(input, _TrackedTensor) and d_in == -1:
        return get_active_engine().ensure_tape().log_softmax(input)
    if isinstance(input, Tensor) and (d_in == -1 or d_in == len(input.shape) - 1):
        return _compute.log_softmax(input)
    a = _to_np(input, dtype=_syn.float64)
    d = _normalize_dim(d_in, a.ndim)
    m = _syn.max(a, axis=d, keepdims=True)
    out = (a - m) - _syn.log(_syn.sum(_syn.exp(a - m), axis=d, keepdims=True))
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def leaky_relu(input: Any, negative_slope: float = 0.01):
    ns = float(negative_slope)
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        pos = tape.relu(input)
        neg = tape.scale(tape.neg(tape.relu(tape.neg(input))), ns)
        return tape.add(pos, neg)
    if isinstance(input, Tensor):
        pos = input.relu()
        neg = ((-input).relu()) * (-ns)
        return pos + neg
    a = _to_np(input)
    return _wrap_like(_syn.where(a >= 0, a, a * ns).astype(a.dtype), input)


def elu(input: Any, alpha: float = 1.0):
    al = float(alpha)
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        pos = tape.relu(input)
        neg_x = tape.neg(tape.relu(tape.neg(input)))
        ones = tape.leaf(Tensor.ones(list(input.tensor().shape)), requires_grad=False)
        neg = tape.scale(tape.sub(tape.exp(neg_x), ones), al)
        return tape.add(pos, neg)
    a = _to_np(input, dtype=_syn.float64)
    return _from_np(_syn.where(a > 0, a, al * (_syn.exp(_syn.minimum(a, 0.0)) - 1.0)).astype(_syn.float32), device=_tensor_device(input))


def selu(input: Any):
    alpha = 1.6732632423543772
    scale = 1.0507009873554805
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        pos = tape.relu(input)
        neg_x = tape.neg(tape.relu(tape.neg(input)))
        ones = tape.leaf(Tensor.ones(list(input.tensor().shape)), requires_grad=False)
        neg = tape.scale(tape.sub(tape.exp(neg_x), ones), alpha)
        return tape.scale(tape.add(pos, neg), scale)
    a = _to_np(input, dtype=_syn.float64)
    out = scale * _syn.where(a > 0, a, alpha * (_syn.exp(_syn.minimum(a, 0.0)) - 1.0))
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def celu(input: Any, alpha: float = 1.0):
    al = float(alpha)
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        pos = tape.relu(input)
        neg_x = tape.scale(tape.neg(tape.relu(tape.neg(input))), 1.0 / al)
        ones = tape.leaf(Tensor.ones(list(input.tensor().shape)), requires_grad=False)
        neg = tape.scale(tape.sub(tape.exp(neg_x), ones), al)
        return tape.add(pos, neg)
    a = _to_np(input, dtype=_syn.float64)
    out = _syn.maximum(0.0, a) + _syn.minimum(0.0, al * (_syn.exp(_syn.minimum(a / al, 0.0)) - 1.0))
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def mish(input: Any):
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        ones = tape.leaf(Tensor.ones(list(input.tensor().shape)), requires_grad=False)
        sp = tape.add(tape.relu(input), tape.log(tape.add(ones, tape.exp(tape.neg(tape.abs(input))))))
        return tape.mul(input, tape.tanh(sp))
    a = _to_np(input, dtype=_syn.float64)
    sp = _syn.log1p(_syn.exp(-_syn.abs(a))) + _syn.maximum(a, 0.0)
    return _from_np((a * _syn.tanh(sp)).astype(_syn.float32), device=_tensor_device(input))


def hardswish(input: Any):
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        three = tape.leaf(Tensor.zeros(list(input.tensor().shape), device=input.tensor().device).fill_(3.0), requires_grad=False)
        gate = tape.scale(tape.clamp(tape.add(input, three), 0.0, 6.0), 1.0 / 6.0)
        return tape.mul(input, gate)
    if isinstance(input, Tensor):
        return input * ((input + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0))
    a = _to_np(input, dtype=_syn.float64)
    out = a * _syn.clip(a + 3.0, 0.0, 6.0) / 6.0
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def hardsigmoid(input: Any):
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        three = tape.leaf(Tensor.zeros(list(input.tensor().shape), device=input.tensor().device).fill_(3.0), requires_grad=False)
        return tape.scale(tape.clamp(tape.add(input, three), 0.0, 6.0), 1.0 / 6.0)
    if isinstance(input, Tensor):
        return (input + 3.0).clamp(0.0, 6.0) * (1.0 / 6.0)
    a = _to_np(input, dtype=_syn.float64)
    return _from_np((_syn.clip(a + 3.0, 0.0, 6.0) / 6.0).astype(_syn.float32), device=_tensor_device(input))


def hardtanh(input: Any, min_val: float = -1.0, max_val: float = 1.0):
    lo, hi = float(min_val), float(max_val)
    if isinstance(input, _TrackedTensor):
        return get_active_engine().ensure_tape().clamp(input, lo, hi)
    if isinstance(input, Tensor):
        return input.clamp(lo, hi)
    return _wrap_like(_syn.clip(_to_np(input), lo, hi), input)


def relu6(input: Any):
    return hardtanh(input, 0.0, 6.0)


def softplus(input: Any, beta: float = 1.0, threshold: float = 20.0):
    b, thr = float(beta), float(threshold)
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        bx = tape.scale(input, b) if b != 1.0 else input
        ones = tape.leaf(Tensor.ones(list(input.tensor().shape)), requires_grad=False)
        sp = tape.add(tape.relu(bx), tape.log(tape.add(ones, tape.exp(tape.neg(tape.abs(bx))))))
        return tape.scale(sp, 1.0 / b) if b != 1.0 else sp
    a = _to_np(input, dtype=_syn.float64)
    bx = b * a
    out = _syn.where(bx > thr, a, _syn.log1p(_syn.exp(_syn.minimum(bx, thr))) / b)
    return _from_np(out.astype(_syn.float32), device=_tensor_device(input))


def softsign(input: Any):
    if isinstance(input, _TrackedTensor):
        tape = get_active_engine().ensure_tape()
        ones = tape.leaf(Tensor.ones(list(input.tensor().shape)), requires_grad=False)
        return tape.div(input, tape.add(ones, tape.abs(input)))
    if isinstance(input, Tensor):
        return input / (input.abs() + 1.0)
    a = _to_np(input, dtype=_syn.float64)
    return _from_np((a / (1.0 + _syn.abs(a))).astype(_syn.float32), device=_tensor_device(input))


def glu(input: Any, dim: int = -1):
    if isinstance(input, Tensor):
        d = _normalize_dim(int(dim), len(input.shape))
        if int(input.shape[d]) % 2 == 0:
            first, second = input.chunk(2, d)
            return first.contiguous() * second.contiguous().sigmoid()
    a = _to_np(input, dtype=_syn.float64)
    d = _normalize_dim(int(dim), a.ndim)
    first, second = _syn.split(a, 2, axis=d)
    sig = 1.0 / (1.0 + _syn.exp(-_syn.clip(second, -60.0, 60.0)))
    return _from_np((first * sig).astype(_syn.float32), device=_tensor_device(input))


def prelu(input: Any, weight: Any):
    if isinstance(input, Tensor) and isinstance(weight, Tensor):
        try:
            return _compute.prelu(input, weight)
        except Exception:
            pass
    x = _to_np(input, dtype=_syn.float64)
    w = _to_np(weight, dtype=_syn.float64)
    if w.size > 1 and x.ndim >= 2:
        shape = [1] * x.ndim
        shape[1] = w.size
        w = w.reshape(shape)
    return _from_np(_syn.where(x >= 0, x, x * w).astype(_syn.float32), device=_tensor_device(input))


def cosine_similarity(x1: Any, x2: Any, dim: int = 1, eps: float = 1e-8):
    from synop import analysis as _sanalysis

    a = _to_np(x1, dtype=_syn.float64)
    b = _to_np(x2, dtype=_syn.float64)
    d = _normalize_dim(int(dim), a.ndim)
    num = _syn.sum(a * b, axis=d)
    a_m = _syn.moveaxis(a, d, -1)
    b_m = _syn.moveaxis(b, d, -1)
    lead = a_m.shape[:-1]
    af = a_m.reshape(-1, a_m.shape[-1])
    bf = b_m.reshape(-1, b_m.shape[-1])
    na = _syn.array([_sanalysis.vector_norm(r.tolist(), "l2") for r in af], dtype=_syn.float64).reshape(lead)
    nb = _syn.array([_sanalysis.vector_norm(r.tolist(), "l2") for r in bf], dtype=_syn.float64).reshape(lead)
    den = _syn.maximum(na * nb, float(eps))
    return _from_np((num / den).astype(_syn.float32), device=_tensor_device(x1))


def pairwise_distance(x1: Any, x2: Any, p: float = 2.0, eps: float = 1e-6, keepdim: bool = False):
    a = _to_np(x1, dtype=_syn.float64)
    b = _to_np(x2, dtype=_syn.float64)
    dist = _syn.sum(_syn.abs(a - b + float(eps)) ** float(p), axis=-1, keepdims=bool(keepdim)) ** (1.0 / float(p))
    return _from_np(dist.astype(_syn.float32), device=_tensor_device(x1))


__all__ = [
    "linear", "embedding", "one_hot", "scaled_dot_product_attention",
    "conv1d", "conv2d", "conv3d", "conv_transpose1d", "conv_transpose2d", "conv_transpose3d",
    "max_pool1d", "max_pool2d", "max_pool3d", "avg_pool1d", "avg_pool2d", "avg_pool3d",
    "adaptive_avg_pool1d", "adaptive_avg_pool2d", "adaptive_avg_pool3d", "adaptive_max_pool2d",
    "batch_norm", "layer_norm", "group_norm", "instance_norm", "rms_norm", "normalize",
    "dropout", "pad", "interpolate", "grid_sample", "affine_grid",
    "unfold", "fold", "pixel_shuffle", "pixel_unshuffle",
    "log_softmax", "leaky_relu", "elu", "selu", "celu", "mish",
    "hardswish", "hardsigmoid", "hardtanh", "relu6", "softplus", "softsign", "glu", "prelu",
    "cosine_similarity", "pairwise_distance",
]
