"""PyTorch-compatible functional losses (20 ops) and `nn.*Loss` module classes (21 classes)."""

from __future__ import annotations

import math
from typing import Any, Callable, Optional
from synop.l3_tensor_math import _nd as _syn

from synop._core import Tensor, autograd as _ag, compute as _compute
from synop.l4_nn_inspect._nn_module import Module
from synop.l3_tensor_math.engine import LossValue, get_active_engine
from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np

_TrackedTensor = _ag.TrackedTensor


def _is_tracked(x: Any) -> bool:
    return isinstance(x, _TrackedTensor)


def _raw_tensor(x: Any) -> Any:
    if isinstance(x, _TrackedTensor):
        return x.tensor()
    if isinstance(x, Tensor):
        return x
    return _from_np(_syn.asarray(x, dtype=_syn.float32))


def _reduce(arr: _syn.ndarray, reduction: str) -> _syn.ndarray:
    if reduction == "none":
        return arr
    if reduction == "sum":
        return _syn.array([float(_syn.sum(arr))], dtype=arr.dtype)
    if reduction == "mean":
        return _syn.array([float(_syn.mean(arr)) if arr.size > 0 else 0.0], dtype=arr.dtype)
    if reduction == "batchmean":
        b = arr.shape[0] if arr.ndim > 0 and arr.shape[0] > 0 else 1
        return _syn.array([float(_syn.sum(arr) / b)], dtype=arr.dtype)
    raise ValueError(f"Unsupported reduction: {reduction}")


def _wrap_loss(arr: _syn.ndarray, ref: Any) -> Any:
    return _from_np(arr.astype(_syn.float32, copy=False), device=_tensor_device(ref))


# ---------------------------------------------------------------------------
# Functional Losses (complete PyTorch torch.nn.functional coverage)
# ---------------------------------------------------------------------------


def nll_loss(
    input: Any,
    target: Any,
    weight: Any = None,
    ignore_index: int = -100,
    reduction: str = "mean",
):
    if _is_tracked(input) and weight is None:
        eng = get_active_engine()
        tape = eng.ensure_tape()
        t_raw = _raw_tensor(target)
        ign = int(ignore_index) if ignore_index >= 0 else None
        loss_val, loss_id = tape.nll_loss(input, t_raw, ign, reduction)
        return LossValue(loss_val, loss_id, eng)
    if isinstance(input, Tensor) and input.dim() == 2 and weight is None and reduction in ("mean", "sum"):
        t_u32 = target.cast("u32") if isinstance(target, Tensor) else _from_np(_to_np(target).astype(_syn.uint32), device=_tensor_device(input))
        ign = int(ignore_index) if ignore_index >= 0 else None
        loss_val, _ = _compute.nll_loss_fwd_bwd(input, t_u32, ign, reduction)
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    x = _to_np(input, dtype=_syn.float64)
    t = _to_np(target).astype(_syn.int64)
    w = _to_np(weight, dtype=_syn.float64) if weight is not None else None
    if x.ndim == 2:
        n = x.shape[0]
        valid = t != int(ignore_index)
        safe_t = _syn.where(valid, t, 0)
        losses = -x[_syn.arange(n), safe_t]
        if w is not None:
            wt = _syn.where(valid, w[safe_t], 0.0)
            losses = losses * wt
        else:
            wt = valid.astype(_syn.float64)
            losses = _syn.where(valid, losses, 0.0)
    else:
        # [N, C, d1, ...]
        x_t = _syn.moveaxis(x, 1, -1).reshape(-1, x.shape[1])
        t_f = t.reshape(-1)
        valid = t_f != int(ignore_index)
        safe_t = _syn.where(valid, t_f, 0)
        losses = -x_t[_syn.arange(t_f.size), safe_t]
        if w is not None:
            wt = _syn.where(valid, w[safe_t], 0.0)
            losses = losses * wt
        else:
            wt = valid.astype(_syn.float64)
            losses = _syn.where(valid, losses, 0.0)
        losses = losses.reshape(t.shape)
        wt = wt.reshape(t.shape)

    if reduction == "none":
        return _wrap_loss(losses, input)
    if reduction == "sum":
        return _wrap_loss(_syn.array([_syn.sum(losses)]), input)
    if reduction == "mean":
        denom = float(_syn.sum(wt))
        return _wrap_loss(_syn.array([_syn.sum(losses) / denom if denom > 0 else 0.0]), input)
    raise ValueError(f"Unsupported reduction: {reduction}")


def cross_entropy_loss_fn(
    input: Any,
    target: Any,
    weight: Any = None,
    ignore_index: int = -100,
    reduction: str = "mean",
    label_smoothing: float = 0.0,
):
    if _is_tracked(input) and weight is None and ignore_index == -100 and reduction == "mean" and label_smoothing == 0.0:
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.cross_entropy_loss(input, _raw_tensor(target))
        return LossValue(loss_val, loss_id, eng)
    if (
        isinstance(input, Tensor)
        and input.dim() == 2
        and weight is None
        and ignore_index == -100
        and reduction == "mean"
        and label_smoothing == 0.0
        and (not isinstance(target, Tensor) or not target.is_floating_point())
    ):
        t_u32 = target.cast("u32") if isinstance(target, Tensor) else _from_np(_to_np(target).astype(_syn.uint32), device=_tensor_device(input))
        loss_val, _ = _compute.cross_entropy_fwd_bwd(input, t_u32)
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    x = _to_np(input, dtype=_syn.float64)
    t = _to_np(target)
    # log_softmax along dim=1
    m = _syn.max(x, axis=1, keepdims=True)
    log_probs = (x - m) - _syn.log(_syn.sum(_syn.exp(x - m), axis=1, keepdims=True))
    if t.ndim == x.ndim and _syn.issubdtype(t.dtype, _syn.floating):
        # Soft-target class probabilities
        c = x.shape[1]
        if label_smoothing > 0.0:
            t = t * (1.0 - label_smoothing) + label_smoothing / c
        if weight is not None:
            w = _to_np(weight, dtype=_syn.float64).reshape((1, c) + (1,) * (x.ndim - 2))
            per = -_syn.sum(t * log_probs * w, axis=1)
        else:
            per = -_syn.sum(t * log_probs, axis=1)
        return _wrap_loss(_reduce(per, reduction), input)

    t_idx = t.astype(_syn.int64)
    if label_smoothing <= 0.0:
        return nll_loss(_from_np(log_probs.astype(_syn.float32)), target, weight=weight, ignore_index=ignore_index, reduction=reduction)

    c = x.shape[1]
    eps = float(label_smoothing)
    lp_2d = _syn.moveaxis(log_probs, 1, -1).reshape(-1, c)
    t_f = t_idx.reshape(-1)
    valid = t_f != int(ignore_index)
    safe_t = _syn.where(valid, t_f, 0)
    nll = -lp_2d[_syn.arange(t_f.size), safe_t]
    smooth = -_syn.mean(lp_2d, axis=-1)
    if weight is not None:
        w = _to_np(weight, dtype=_syn.float64)
        nll = nll * w[safe_t]
        smooth = -_syn.sum(lp_2d * w[None, :], axis=-1) / c
        wt = _syn.where(valid, w[safe_t], 0.0)
    else:
        wt = valid.astype(_syn.float64)
    per = _syn.where(valid, (1.0 - eps) * nll + eps * smooth, 0.0).reshape(t_idx.shape)
    if reduction == "none":
        return _wrap_loss(per, input)
    if reduction == "sum":
        return _wrap_loss(_syn.array([_syn.sum(per)]), input)
    if reduction == "mean":
        denom = float(_syn.sum(wt))
        return _wrap_loss(_syn.array([_syn.sum(per) / denom if denom > 0 else 0.0]), input)
    raise ValueError(f"Unsupported reduction: {reduction}")


def binary_cross_entropy(input: Any, target: Any, weight: Any = None, reduction: str = "mean"):
    p = _syn.clip(_to_np(input, dtype=_syn.float64), 1e-12, 1.0 - 1e-12)
    y = _to_np(target, dtype=_syn.float64)
    loss = -(y * _syn.log(p) + (1.0 - y) * _syn.log(1.0 - p))
    if weight is not None:
        loss = loss * _to_np(weight, dtype=_syn.float64)
    return _wrap_loss(_reduce(loss, reduction), input)


def binary_cross_entropy_with_logits(
    input: Any,
    target: Any,
    weight: Any = None,
    reduction: str = "mean",
    pos_weight: Any = None,
):
    if _is_tracked(input) and weight is None and pos_weight is None and reduction == "mean":
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.bce_with_logits_loss(input, _raw_tensor(target))
        return LossValue(loss_val, loss_id, eng)
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    max_val = _syn.maximum(-x, 0.0)
    if pos_weight is not None:
        pw = _to_np(pos_weight, dtype=_syn.float64)
        log_w = (pw - 1.0) * y + 1.0
        loss = (1.0 - y) * x + log_w * (_syn.log(_syn.exp(-max_val) + _syn.exp(-x - max_val)) + max_val)
    else:
        loss = x - x * y + max_val + _syn.log(_syn.exp(-max_val) + _syn.exp(-x - max_val))
    if weight is not None:
        loss = loss * _to_np(weight, dtype=_syn.float64)
    return _wrap_loss(_reduce(loss, reduction), input)


def l1_loss(input: Any, target: Any, reduction: str = "mean"):
    if _is_tracked(input) and reduction == "mean":
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.l1_loss(input, _raw_tensor(target))
        return LossValue(loss_val, loss_id, eng)
    if isinstance(input, Tensor) and isinstance(target, Tensor) and reduction == "mean" and input.shape == target.shape:
        loss_val, _ = _compute.l1_loss_fwd_bwd(input, target)
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    diff = _syn.abs(_to_np(input, dtype=_syn.float64) - _to_np(target, dtype=_syn.float64))
    return _wrap_loss(_reduce(diff, reduction), input)


def mse_loss_fn(input: Any, target: Any, reduction: str = "mean"):
    if _is_tracked(input) and reduction == "mean":
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.mse_loss(input, _raw_tensor(target))
        return LossValue(loss_val, loss_id, eng)
    if isinstance(input, Tensor) and isinstance(target, Tensor) and reduction == "mean" and input.shape == target.shape:
        loss_val, _ = _compute.mse_loss_fwd_bwd(input, target)
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    diff = _to_np(input, dtype=_syn.float64) - _to_np(target, dtype=_syn.float64)
    return _wrap_loss(_reduce(diff * diff, reduction), input)


def smooth_l1_loss(input: Any, target: Any, reduction: str = "mean", beta: float = 1.0):
    if _is_tracked(input):
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.smooth_l1_loss(input, _raw_tensor(target), float(beta), reduction)
        return LossValue(loss_val, loss_id, eng)
    if isinstance(input, Tensor) and isinstance(target, Tensor) and reduction in ("mean", "sum") and input.shape == target.shape and beta > 0.0:
        loss_val, _ = _compute.smooth_l1_loss_fwd_bwd(input, target, float(beta), reduction)
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    diff = _syn.abs(_to_np(input, dtype=_syn.float64) - _to_np(target, dtype=_syn.float64))
    b = float(beta)
    if b == 0.0:
        loss = diff
    else:
        loss = _syn.where(diff < b, 0.5 * diff * diff / b, diff - 0.5 * b)
    return _wrap_loss(_reduce(loss, reduction), input)


def huber_loss(input: Any, target: Any, reduction: str = "mean", delta: float = 1.0):
    if _is_tracked(input) and reduction == "mean":
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.huber_loss(input, _raw_tensor(target), float(delta))
        return LossValue(loss_val, loss_id, eng)
    if isinstance(input, Tensor) and isinstance(target, Tensor) and reduction == "mean" and input.shape == target.shape:
        loss_val, _ = _compute.huber_loss_fwd_bwd(input, target, float(delta))
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    diff = _syn.abs(_to_np(input, dtype=_syn.float64) - _to_np(target, dtype=_syn.float64))
    d = float(delta)
    loss = _syn.where(diff < d, 0.5 * diff * diff, d * (diff - 0.5 * d))
    return _wrap_loss(_reduce(loss, reduction), input)


def kl_div(input: Any, target: Any, reduction: str = "mean", log_target: bool = False):
    if _is_tracked(input) and not log_target and reduction == "mean":
        eng = get_active_engine()
        tape = eng.ensure_tape()
        loss_val, loss_id = tape.kl_div_loss(input, _raw_tensor(target))
        return LossValue(loss_val, loss_id, eng)
    if isinstance(input, Tensor) and isinstance(target, Tensor) and not log_target and reduction == "batchmean" and input.shape == target.shape:
        loss_val, _ = _compute.kl_div_fwd_bwd(input, target)
        return _from_np(_syn.array([float(loss_val)], dtype=_syn.float32), device=_tensor_device(input))
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    if log_target:
        loss = _syn.exp(y) * (y - x)
    else:
        safe_y = _syn.where(y > 0, y, 1.0)
        loss = _syn.where(y > 0, y * (_syn.log(safe_y) - x), 0.0)
    return _wrap_loss(_reduce(loss, reduction), input)


def cosine_embedding_loss(
    input1: Any, input2: Any, target: Any, margin: float = 0.0, reduction: str = "mean"
):
    if reduction == "mean" and hasattr(_compute, "cosine_embedding_loss_fwd_bwd"):
        x1_np = _to_np(input1, dtype=_syn.float32)
        x2_np = _to_np(input2, dtype=_syn.float32)
        y_np = _to_np(target, dtype=_syn.float32).reshape(-1)
        if x1_np.ndim == 1:
            x1_np = x1_np[None, :]
            x2_np = x2_np[None, :]
        if x1_np.ndim == 2 and x1_np.shape == x2_np.shape and y_np.size == x1_np.shape[0]:
            dev = _tensor_device(input1)
            loss_val, _, _ = _compute.cosine_embedding_loss_fwd_bwd(
                _from_np(_syn.ascontiguousarray(x1_np), device=dev),
                _from_np(_syn.ascontiguousarray(x2_np), device=dev),
                _from_np(_syn.ascontiguousarray(y_np), device=dev),
                float(margin),
                1e-12,
            )
            return _from_np(_syn.array([loss_val], dtype=_syn.float32), device=dev)
    from synop.l3_tensor_math import analysis as _sanalysis

    x1 = _to_np(input1, dtype=_syn.float64)
    x2 = _to_np(input2, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    if x1.ndim == 1:
        x1 = x1[None, :]
        x2 = x2[None, :]
    n1 = _syn.array([_sanalysis.vector_norm(r.tolist(), "l2") for r in x1], dtype=_syn.float64)
    n2 = _syn.array([_sanalysis.vector_norm(r.tolist(), "l2") for r in x2], dtype=_syn.float64)
    cos = _syn.sum(x1 * x2, axis=-1) / _syn.maximum(n1 * n2, 1e-12)
    loss = _syn.where(y == 1, 1.0 - cos, _syn.maximum(0.0, cos - float(margin)))
    return _wrap_loss(_reduce(loss, reduction), input1)


def margin_ranking_loss(
    input1: Any, input2: Any, target: Any, margin: float = 0.0, reduction: str = "mean"
):
    x1 = _to_np(input1, dtype=_syn.float64)
    x2 = _to_np(input2, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    loss = _syn.maximum(0.0, -y * (x1 - x2) + float(margin))
    return _wrap_loss(_reduce(loss, reduction), input1)


def triplet_margin_loss(
    anchor: Any,
    positive: Any,
    negative: Any,
    margin: float = 1.0,
    p: float = 2.0,
    eps: float = 1e-6,
    swap: bool = False,
    reduction: str = "mean",
):
    a = _to_np(anchor, dtype=_syn.float64)
    pos = _to_np(positive, dtype=_syn.float64)
    neg = _to_np(negative, dtype=_syn.float64)
    d_pos = _syn.sum(_syn.abs(a - pos + eps) ** p, axis=-1) ** (1.0 / p)
    d_neg = _syn.sum(_syn.abs(a - neg + eps) ** p, axis=-1) ** (1.0 / p)
    if swap:
        d_s = _syn.sum(_syn.abs(pos - neg + eps) ** p, axis=-1) ** (1.0 / p)
        d_neg = _syn.minimum(d_neg, d_s)
    loss = _syn.maximum(d_pos - d_neg + float(margin), 0.0)
    return _wrap_loss(_reduce(loss, reduction), anchor)


def poisson_nll_loss(
    input: Any,
    target: Any,
    log_input: bool = True,
    full: bool = False,
    eps: float = 1e-8,
    reduction: str = "mean",
):
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    if log_input:
        loss = _syn.exp(x) - y * x
    else:
        loss = x - y * _syn.log(x + float(eps))
    if full:
        stirling = y * _syn.log(_syn.maximum(y, 1e-30)) - y + 0.5 * _syn.log(2.0 * math.pi * _syn.maximum(y, 1e-30))
        loss = loss + _syn.where(y > 1.0, stirling, 0.0)
    return _wrap_loss(_reduce(loss, reduction), input)


def gaussian_nll_loss(
    input: Any,
    target: Any,
    var: Any,
    full: bool = False,
    eps: float = 1e-6,
    reduction: str = "mean",
):
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    v = _syn.maximum(_to_np(var, dtype=_syn.float64), float(eps))
    loss = 0.5 * (_syn.log(v) + ((x - y) ** 2) / v)
    if full:
        loss = loss + 0.5 * math.log(2.0 * math.pi)
    return _wrap_loss(_reduce(loss, reduction), input)


def hinge_embedding_loss(input: Any, target: Any, margin: float = 1.0, reduction: str = "mean"):
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    loss = _syn.where(y == 1, x, _syn.maximum(0.0, float(margin) - x))
    return _wrap_loss(_reduce(loss, reduction), input)


def soft_margin_loss(input: Any, target: Any, reduction: str = "mean"):
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    loss = _syn.log1p(_syn.exp(-y * x))
    return _wrap_loss(_reduce(loss, reduction), input)


def multi_margin_loss(
    input: Any,
    target: Any,
    p: int = 1,
    margin: float = 1.0,
    weight: Any = None,
    reduction: str = "mean",
):
    x = _to_np(input, dtype=_syn.float64)
    t = _to_np(target).astype(_syn.int64)
    if x.ndim == 1:
        x = x[None, :]
        t = t.reshape(1)
    n, c = x.shape
    w = _to_np(weight, dtype=_syn.float64) if weight is not None else _syn.ones(c, dtype=_syn.float64)
    losses = _syn.zeros(n, dtype=_syn.float64)
    for i in range(n):
        yi = t[i]
        diff = _syn.maximum(0.0, float(margin) - x[i, yi] + x[i]) ** int(p)
        diff[yi] = 0.0
        losses[i] = w[yi] * _syn.sum(diff) / c
    return _wrap_loss(_reduce(losses, reduction), input)


def multilabel_margin_loss(input: Any, target: Any, reduction: str = "mean"):
    x = _to_np(input, dtype=_syn.float64)
    t = _to_np(target).astype(_syn.int64)
    if x.ndim == 1:
        x = x[None, :]
        t = t[None, :]
    n, c = x.shape
    losses = _syn.zeros(n, dtype=_syn.float64)
    for i in range(n):
        pos = []
        for idx in t[i]:
            if idx < 0:
                break
            pos.append(int(idx))
        pos_set = set(pos)
        s = 0.0
        for yj in pos:
            for k in range(c):
                if k not in pos_set:
                    s += max(0.0, 1.0 - (x[i, yj] - x[i, k]))
        losses[i] = s / c
    return _wrap_loss(_reduce(losses, reduction), input)


def multilabel_soft_margin_loss(input: Any, target: Any, weight: Any = None, reduction: str = "mean"):
    x = _to_np(input, dtype=_syn.float64)
    y = _to_np(target, dtype=_syn.float64)
    if x.ndim == 1:
        x = x[None, :]
        y = y[None, :]
    # -(y * log(sigmoid(x)) + (1 - y) * log(sigmoid(-x)))
    log_sig_pos = -_syn.logaddexp(0.0, -x)
    log_sig_neg = -_syn.logaddexp(0.0, x)
    per = -(y * log_sig_pos + (1.0 - y) * log_sig_neg)
    if weight is not None:
        per = per * _to_np(weight, dtype=_syn.float64)
    losses = _syn.mean(per, axis=-1)
    return _wrap_loss(_reduce(losses, reduction), input)


# ---------------------------------------------------------------------------
# nn.*Loss Module Classes (all 21 standard PyTorch Loss classes)
# ---------------------------------------------------------------------------


class _Loss(Module):
    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction


class CrossEntropyLoss(_Loss):
    def __init__(self, weight: Any = None, ignore_index: int = -100, reduction: str = "mean", label_smoothing: float = 0.0):
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(self, input: Any, target: Any):
        return cross_entropy_loss_fn(input, target, weight=self.weight, ignore_index=self.ignore_index, reduction=self.reduction, label_smoothing=self.label_smoothing)


class NLLLoss(_Loss):
    def __init__(self, weight: Any = None, ignore_index: int = -100, reduction: str = "mean"):
        super().__init__(reduction)
        self.weight = weight
        self.ignore_index = ignore_index

    def forward(self, input: Any, target: Any):
        return nll_loss(input, target, weight=self.weight, ignore_index=self.ignore_index, reduction=self.reduction)


class BCELoss(_Loss):
    def __init__(self, weight: Any = None, reduction: str = "mean"):
        super().__init__(reduction)
        self.weight = weight

    def forward(self, input: Any, target: Any):
        return binary_cross_entropy(input, target, weight=self.weight, reduction=self.reduction)


class BCEWithLogitsLoss(_Loss):
    def __init__(self, weight: Any = None, reduction: str = "mean", pos_weight: Any = None):
        super().__init__(reduction)
        self.weight = weight
        self.pos_weight = pos_weight

    def forward(self, input: Any, target: Any):
        return binary_cross_entropy_with_logits(input, target, weight=self.weight, reduction=self.reduction, pos_weight=self.pos_weight)


class MSELoss(_Loss):
    def forward(self, input: Any, target: Any):
        return mse_loss_fn(input, target, reduction=self.reduction)


class L1Loss(_Loss):
    def forward(self, input: Any, target: Any):
        return l1_loss(input, target, reduction=self.reduction)


class SmoothL1Loss(_Loss):
    def __init__(self, reduction: str = "mean", beta: float = 1.0):
        super().__init__(reduction)
        self.beta = beta

    def forward(self, input: Any, target: Any):
        return smooth_l1_loss(input, target, reduction=self.reduction, beta=self.beta)


class HuberLoss(_Loss):
    def __init__(self, reduction: str = "mean", delta: float = 1.0):
        super().__init__(reduction)
        self.delta = delta

    def forward(self, input: Any, target: Any):
        return huber_loss(input, target, reduction=self.reduction, delta=self.delta)


class KLDivLoss(_Loss):
    def __init__(self, reduction: str = "mean", log_target: bool = False):
        super().__init__(reduction)
        self.log_target = log_target

    def forward(self, input: Any, target: Any):
        return kl_div(input, target, reduction=self.reduction, log_target=self.log_target)


class CTCLoss(_Loss):
    def __init__(self, blank: int = 0, reduction: str = "mean", zero_infinity: bool = False):
        super().__init__(reduction)
        self.blank = blank
        self.zero_infinity = zero_infinity

    def forward(self, log_probs: Any, targets: Any, input_lengths: Any, target_lengths: Any):
        from synop.l4_nn_inspect.functional_ext import ctc_loss
        return ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=self.blank, reduction=self.reduction, zero_infinity=self.zero_infinity)


class CosineEmbeddingLoss(_Loss):
    def __init__(self, margin: float = 0.0, reduction: str = "mean"):
        super().__init__(reduction)
        self.margin = margin

    def forward(self, input1: Any, input2: Any, target: Any):
        return cosine_embedding_loss(input1, input2, target, margin=self.margin, reduction=self.reduction)


class MarginRankingLoss(_Loss):
    def __init__(self, margin: float = 0.0, reduction: str = "mean"):
        super().__init__(reduction)
        self.margin = margin

    def forward(self, input1: Any, input2: Any, target: Any):
        return margin_ranking_loss(input1, input2, target, margin=self.margin, reduction=self.reduction)


class TripletMarginLoss(_Loss):
    def __init__(self, margin: float = 1.0, p: float = 2.0, eps: float = 1e-6, swap: bool = False, reduction: str = "mean"):
        super().__init__(reduction)
        self.margin = margin
        self.p = p
        self.eps = eps
        self.swap = swap

    def forward(self, anchor: Any, positive: Any, negative: Any):
        return triplet_margin_loss(anchor, positive, negative, margin=self.margin, p=self.p, eps=self.eps, swap=self.swap, reduction=self.reduction)


class TripletMarginWithDistanceLoss(_Loss):
    def __init__(self, distance_function: Optional[Callable] = None, margin: float = 1.0, swap: bool = False, reduction: str = "mean"):
        super().__init__(reduction)
        self.distance_function = distance_function
        self.margin = margin
        self.swap = swap

    def forward(self, anchor: Any, positive: Any, negative: Any):
        if self.distance_function is None:
            return triplet_margin_loss(anchor, positive, negative, margin=self.margin, swap=self.swap, reduction=self.reduction)
        d_pos = _to_np(self.distance_function(anchor, positive), dtype=_syn.float64)
        d_neg = _to_np(self.distance_function(anchor, negative), dtype=_syn.float64)
        if self.swap:
            d_s = _to_np(self.distance_function(positive, negative), dtype=_syn.float64)
            d_neg = _syn.minimum(d_neg, d_s)
        loss = _syn.maximum(d_pos - d_neg + float(self.margin), 0.0)
        return _wrap_loss(_reduce(loss, self.reduction), anchor)


class PoissonNLLLoss(_Loss):
    def __init__(self, log_input: bool = True, full: bool = False, eps: float = 1e-8, reduction: str = "mean"):
        super().__init__(reduction)
        self.log_input = log_input
        self.full = full
        self.eps = eps

    def forward(self, input: Any, target: Any):
        return poisson_nll_loss(input, target, log_input=self.log_input, full=self.full, eps=self.eps, reduction=self.reduction)


class GaussianNLLLoss(_Loss):
    def __init__(self, full: bool = False, eps: float = 1e-6, reduction: str = "mean"):
        super().__init__(reduction)
        self.full = full
        self.eps = eps

    def forward(self, input: Any, target: Any, var: Any):
        return gaussian_nll_loss(input, target, var, full=self.full, eps=self.eps, reduction=self.reduction)


class HingeEmbeddingLoss(_Loss):
    def __init__(self, margin: float = 1.0, reduction: str = "mean"):
        super().__init__(reduction)
        self.margin = margin

    def forward(self, input: Any, target: Any):
        return hinge_embedding_loss(input, target, margin=self.margin, reduction=self.reduction)


class SoftMarginLoss(_Loss):
    def forward(self, input: Any, target: Any):
        return soft_margin_loss(input, target, reduction=self.reduction)


class MultiMarginLoss(_Loss):
    def __init__(self, p: int = 1, margin: float = 1.0, weight: Any = None, reduction: str = "mean"):
        super().__init__(reduction)
        self.p = p
        self.margin = margin
        self.weight = weight

    def forward(self, input: Any, target: Any):
        return multi_margin_loss(input, target, p=self.p, margin=self.margin, weight=self.weight, reduction=self.reduction)


class MultiLabelMarginLoss(_Loss):
    def forward(self, input: Any, target: Any):
        return multilabel_margin_loss(input, target, reduction=self.reduction)


class MultiLabelSoftMarginLoss(_Loss):
    def __init__(self, weight: Any = None, reduction: str = "mean"):
        super().__init__(reduction)
        self.weight = weight

    def forward(self, input: Any, target: Any):
        return multilabel_soft_margin_loss(input, target, weight=self.weight, reduction=self.reduction)


__all__ = [
    "nll_loss",
    "cross_entropy_loss_fn",
    "binary_cross_entropy",
    "binary_cross_entropy_with_logits",
    "l1_loss",
    "mse_loss_fn",
    "smooth_l1_loss",
    "huber_loss",
    "kl_div",
    "cosine_embedding_loss",
    "margin_ranking_loss",
    "triplet_margin_loss",
    "poisson_nll_loss",
    "gaussian_nll_loss",
    "hinge_embedding_loss",
    "soft_margin_loss",
    "multi_margin_loss",
    "multilabel_margin_loss",
    "multilabel_soft_margin_loss",
    "CrossEntropyLoss",
    "NLLLoss",
    "BCELoss",
    "BCEWithLogitsLoss",
    "MSELoss",
    "L1Loss",
    "SmoothL1Loss",
    "HuberLoss",
    "KLDivLoss",
    "CTCLoss",
    "CosineEmbeddingLoss",
    "MarginRankingLoss",
    "TripletMarginLoss",
    "TripletMarginWithDistanceLoss",
    "PoissonNLLLoss",
    "GaussianNLLLoss",
    "HingeEmbeddingLoss",
    "SoftMarginLoss",
    "MultiMarginLoss",
    "MultiLabelMarginLoss",
    "MultiLabelSoftMarginLoss",
]
