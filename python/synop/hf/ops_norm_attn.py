"""Pure-SynOP normalization, Lp-norm, softmax, SDPA, and MultiheadAttention operators."""

from __future__ import annotations

import math
from typing import Any, Optional, Sequence, Tuple

from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.bridge import (
    _as_f32_if_needed,
    _cast_back,
    _norm_dim,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
)
from synop.hf.ops_core import _synop_linear, _synop_matmul, _synop_reduce


def _synop_layernorm(
    x: SynopTensor,
    normalized_shape: Sequence[int],
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    eps: float,
) -> SynopTensor:
    ns = [int(s) for s in normalized_shape]
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    w32 = weight.cast("float32") if weight is not None else None
    b32 = bias.cast("float32") if bias is not None else None
    if len(ns) == 1:
        y = _compute.layernorm(x32, w32, b32, float(eps))
        return _cast_back(y, x_dt)
    shape = [int(d) for d in x32.shape]
    norm_numel = 1
    for d in ns:
        norm_numel *= d
    lead_shape = shape[: len(shape) - len(ns)]
    lead_n = 1
    for d in lead_shape:
        lead_n *= d
    wf = w32.reshape([norm_numel]) if w32 is not None else None
    bf = b32.reshape([norm_numel]) if b32 is not None else None
    y = _compute.layernorm(x32.reshape([lead_n, norm_numel]), wf, bf, float(eps))
    return _cast_back(y.reshape(shape), x_dt)


def _synop_rmsnorm(
    x: SynopTensor,
    normalized_shape: Sequence[int],
    weight: Optional[SynopTensor],
    eps: Optional[float],
) -> SynopTensor:
    e = 1e-6 if eps is None else float(eps)
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    d = int(normalized_shape[-1])
    w32 = weight.cast("float32") if weight is not None else SynopTensor.ones([d], device=str(x32.device))
    y = _compute.rmsnorm(x32, w32, e)
    return _cast_back(y, x_dt)


def _synop_batchnorm(
    x: SynopTensor,
    running_mean: Optional[SynopTensor],
    running_var: Optional[SynopTensor],
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    training: bool,
    momentum: float,
    eps: float,
) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    shape = [int(d) for d in x32.shape]
    c = shape[1]
    dev = str(x32.device)
    w32 = weight.cast("float32") if weight is not None else SynopTensor.ones([c], device=dev)
    b32 = bias.cast("float32") if bias is not None else SynopTensor.zeros([c], device=dev)
    if len(shape) == 4 and running_mean is not None and running_var is not None:
        rm = running_mean.cast("float32")
        rv = running_var.cast("float32")
        res = _compute.batchnorm2d(x32, w32, b32, rm, rv, bool(training), float(momentum), float(eps))
        y = res[0] if isinstance(res, tuple) else res
        return _cast_back(y, x_dt)
    bcast = [1] * len(shape)
    bcast[1] = c
    if not training and running_mean is not None and running_var is not None:
        m = running_mean.cast("float32").reshape(bcast)
        v = running_var.cast("float32").reshape(bcast)
    else:
        axes = [i for i in range(len(shape)) if i != 1]
        m = _synop_reduce(x32, "mean", axes, True)
        diff = _compute.binary_broadcast(x32, m, "sub")
        v = _synop_reduce(_compute.binary_broadcast(diff, diff, "mul"), "mean", axes, True)
    eps_t = SynopTensor.from_list([float(eps)], [1], device=dev)
    inv_std = _compute.unary_math(_compute.binary_broadcast(v, eps_t, "add"), "rsqrt", 0.0, 0.0)
    out = _compute.binary_broadcast(_compute.binary_broadcast(x32, m, "sub"), inv_std, "mul")
    out = _compute.binary_broadcast(out, w32.reshape(bcast), "mul")
    out = _compute.binary_broadcast(out, b32.reshape(bcast), "add")
    return _cast_back(out, x_dt)


def _synop_groupnorm(
    x: SynopTensor,
    num_groups: int,
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    eps: float,
) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    c = int(x32.shape[1])
    dev = str(x32.device)
    w32 = weight.cast("float32") if weight is not None else SynopTensor.ones([c], device=dev)
    b32 = bias.cast("float32") if bias is not None else SynopTensor.zeros([c], device=dev)
    y = _compute.groupnorm(x32, w32, b32, int(num_groups), float(eps))
    return _cast_back(y, x_dt)


def _synop_instancenorm(
    x: SynopTensor,
    weight: Optional[SynopTensor],
    bias: Optional[SynopTensor],
    eps: float,
) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    shape = [int(d) for d in x32.shape]
    c = shape[1]
    dev = str(x32.device)
    axes = list(range(2, len(shape)))
    m = _synop_reduce(x32, "mean", axes, True)
    diff = _compute.binary_broadcast(x32, m, "sub")
    v = _synop_reduce(_compute.binary_broadcast(diff, diff, "mul"), "mean", axes, True)
    eps_t = SynopTensor.from_list([float(eps)], [1], device=dev)
    inv_std = _compute.unary_math(_compute.binary_broadcast(v, eps_t, "add"), "rsqrt", 0.0, 0.0)
    out = _compute.binary_broadcast(diff, inv_std, "mul")
    bcast = [1] * len(shape)
    bcast[1] = c
    if weight is not None:
        out = _compute.binary_broadcast(out, weight.cast("float32").reshape(bcast), "mul")
    if bias is not None:
        out = _compute.binary_broadcast(out, bias.cast("float32").reshape(bcast), "add")
    return _cast_back(out, x_dt)


def _synop_norm(x: SynopTensor, ord_val: Any, dim: Any, keepdim: bool) -> Optional[SynopTensor]:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    if ord_val is None or ord_val in (2, 2.0, "fro"):
        sq = _compute.binary_broadcast(x32, x32, "mul")
        s = _synop_reduce(sq, "sum", dim, keepdim)
        return _cast_back(_compute.unary_math(s, "sqrt", 0.0, 0.0), x_dt)
    if ord_val in (1, 1.0):
        a = _compute.unary_math(x32, "abs", 0.0, 0.0)
        return _cast_back(_synop_reduce(a, "sum", dim, keepdim), x_dt)
    if isinstance(ord_val, (int, float)) and ord_val > 0 and math.isfinite(float(ord_val)):
        p = float(ord_val)
        a = _compute.unary_math(x32, "abs", 0.0, 0.0)
        ap = _compute.unary_math(a, "pow", p, 0.0)
        s = _synop_reduce(ap, "sum", dim, keepdim)
        return _cast_back(_compute.unary_math(s, "pow", 1.0 / p, 0.0), x_dt)
    return None


def _synop_weight_norm(v: SynopTensor, g: SynopTensor, dim: int = 0) -> SynopTensor:
    v32, v_dt = _as_f32_if_needed(v, allow_half=False)
    g32 = g.cast("float32")
    rank = len(v32.shape)
    axes: Any = None if int(dim) == -1 else [i for i in range(rank) if i != _norm_dim(int(dim), rank)]
    v_sq = _compute.binary_broadcast(v32, v32, "mul")
    norm_sq = _synop_reduce(v_sq, "sum", axes, True)
    norm = _compute.unary_math(norm_sq, "sqrt", 0.0, 0.0)
    scale = _compute.binary_broadcast(g32, norm, "div")
    return _cast_back(_compute.binary_broadcast(v32, scale, "mul"), v_dt)


def _synop_softmax(x: SynopTensor, dim: Optional[int], log_mode: bool = False) -> SynopTensor:
    rank = len(x.shape)
    d = rank - 1 if dim is None else _norm_dim(int(dim), rank)
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    if d == rank - 1:
        y = _compute.log_softmax(x32) if log_mode else _compute.softmax(x32)
        return _cast_back(y, x_dt)
    perm = list(range(rank))
    perm[d], perm[rank - 1] = perm[rank - 1], perm[d]
    xt = x32.permute(perm).contiguous()
    yt = _compute.log_softmax(xt) if log_mode else _compute.softmax(xt)
    return _cast_back(yt.permute(perm).contiguous(), x_dt)


def _synop_repeat_kv(t: SynopTensor, repeats: int) -> SynopTensor:
    if repeats == 1:
        return t
    b, h_kv, s, d = [int(x) for x in t.shape]
    return (
        t.reshape([b, h_kv, 1, s, d])
        .expand([b, h_kv, repeats, s, d])
        .contiguous()
        .reshape([b, h_kv * repeats, s, d])
    )


def _synop_sdpa(
    q: SynopTensor,
    k: SynopTensor,
    v: SynopTensor,
    attn_mask: Optional[SynopTensor],
    attn_mask_is_bool: bool,
    dropout_p: float,
    is_causal: bool,
    scale: Optional[float],
    torch: Any,
) -> SynopTensor:
    qd = [int(x) for x in q.shape]
    kd = [int(x) for x in k.shape]
    vd = [int(x) for x in v.shape]
    default_scale = 1.0 / math.sqrt(qd[3]) if len(qd) == 4 and qd[3] > 0 else 0.0
    is_default_scale = scale is None or abs(float(scale) - default_scale) <= 1e-6
    if (
        len(qd) == 4
        and attn_mask is None
        and is_default_scale
        and dropout_p == 0.0
        and qd[3] <= 256
        and qd[3] == kd[3] == vd[3]
        and qd[1] % kd[1] == 0
    ):
        q32, q_dt = _as_f32_if_needed(q, allow_half=True)
        k32, _ = _as_f32_if_needed(k, allow_half=True)
        v32, _ = _as_f32_if_needed(v, allow_half=True)
        if str(q32.dtype) == str(k32.dtype) == str(v32.dtype):
            out, _ = _compute.sdpa(q32, k32, v32, bool(is_causal))
            return _cast_back(out, q_dt)

    q32, q_dt = _as_f32_if_needed(q, allow_half=False)
    k32 = k.cast("float32")
    v32 = v.cast("float32")
    if len(qd) == 4 and qd[1] != kd[1] and qd[1] % kd[1] == 0:
        rep = qd[1] // kd[1]
        k32 = _synop_repeat_kv(k32, rep)
        v32 = _synop_repeat_kv(v32, rep)
    d = qd[-1]
    sc = (1.0 / math.sqrt(d)) if scale is None else float(scale)
    scores = _compute.binary_broadcast(_synop_matmul(q32, k32.transpose(-2, -1)), _synop_scalar_tensor(sc, q32), "mul")

    if is_causal and attn_mask is None:
        sq, sk = qd[-2], kd[-2]
        mask_vals = [0.0 if j <= i else float("-inf") for i in range(sq) for j in range(sk)]
        cmask = SynopTensor.from_list(mask_vals, [1] * (len(qd) - 2) + [sq, sk], device=str(scores.device))
        scores = _compute.binary_broadcast(scores, cmask, "add")

    if attn_mask is not None:
        if attn_mask_is_bool:
            s_shape = [int(x) for x in scores.shape]
            m_shape = [int(x) for x in attn_mask.shape]
            if len(m_shape) < len(s_shape):
                m_shape = [1] * (len(s_shape) - len(m_shape)) + m_shape
            m_exp = attn_mask.reshape(m_shape).expand(s_shape).contiguous()
            neg_inf = SynopTensor.from_list([float("-inf")], [1], device=str(scores.device)).expand(s_shape).contiguous()
            scores = _compute.where_select(m_exp, scores, neg_inf)
        else:
            scores = _compute.binary_broadcast(scores, attn_mask.cast("float32"), "add")

    probs = _compute.softmax(scores)
    return _cast_back(_synop_matmul(probs, v32), q_dt)


def _synop_mha_forward(
    query: Any,
    key: Any,
    value: Any,
    num_heads: int,
    in_proj_weight: Any,
    in_proj_bias: Any,
    out_proj_weight: Any,
    out_proj_bias: Any,
    key_padding_mask: Any,
    need_weights: bool,
    attn_mask: Any,
    use_separate_proj_weight: bool,
    q_proj_weight: Any,
    k_proj_weight: Any,
    v_proj_weight: Any,
    average_attn_weights: bool,
    is_causal: bool,
    torch: Any,
) -> Tuple[Any, Optional[Any]]:
    """Pure-SynOP implementation of `F.multi_head_attention_forward` (CPU & CUDA)."""
    is_batched = query.ndim == 3
    q_in = query if is_batched else query.unsqueeze(1)
    k_in = key if is_batched else key.unsqueeze(1)
    v_in = value if is_batched else value.unsqueeze(1)

    L, B, E = int(q_in.shape[0]), int(q_in.shape[1]), int(q_in.shape[2])
    S = int(k_in.shape[0])
    H = int(num_heads)
    D = E // H

    qs, _, q_dt = _pt_to_synop(q_in, torch)
    ks, _, _ = _pt_to_synop(k_in, torch)
    vs, _, _ = _pt_to_synop(v_in, torch)

    if not use_separate_proj_weight:
        wq_pt, wk_pt, wv_pt = in_proj_weight.chunk(3, dim=0)
    else:
        wq_pt, wk_pt, wv_pt = q_proj_weight, k_proj_weight, v_proj_weight

    if in_proj_bias is not None:
        bq_pt, bk_pt, bv_pt = in_proj_bias.chunk(3, dim=0)
        bqs = _pt_to_synop(bq_pt, torch)[0]
        bks = _pt_to_synop(bk_pt, torch)[0]
        bvs = _pt_to_synop(bv_pt, torch)[0]
    else:
        bqs = bks = bvs = None

    wqs, wks, wvs = _pt_to_synop(wq_pt, torch)[0], _pt_to_synop(wk_pt, torch)[0], _pt_to_synop(wv_pt, torch)[0]
    q4 = _synop_linear(qs, wqs, bqs).reshape([L, B, H, D]).permute([1, 2, 0, 3]).contiguous()
    k4 = _synop_linear(ks, wks, bks).reshape([S, B, H, D]).permute([1, 2, 0, 3]).contiguous()
    v4 = _synop_linear(vs, wvs, bvs).reshape([S, B, H, D]).permute([1, 2, 0, 3]).contiguous()

    merged_mask_s: Optional[SynopTensor] = None
    if attn_mask is not None or key_padding_mask is not None:
        m_pt = None
        if attn_mask is not None:
            am = attn_mask
            if am.ndim == 2:
                am = am.unsqueeze(0).unsqueeze(0)
            elif am.ndim == 3:
                am = am.reshape(B, H, L, S)
            if am.dtype == torch.bool:
                am = torch.zeros_like(am, dtype=q_in.dtype).masked_fill(am, float("-inf"))
            m_pt = am
        if key_padding_mask is not None:
            kpm = key_padding_mask.unsqueeze(1).unsqueeze(2)
            if kpm.dtype == torch.bool:
                kpm = torch.zeros_like(kpm, dtype=q_in.dtype).masked_fill(kpm, float("-inf"))
            m_pt = kpm if m_pt is None else (m_pt + kpm)
        if m_pt is not None:
            merged_mask_s = _pt_to_synop(m_pt, torch)[0]

    attn_weights_pt: Optional[Any] = None
    if not need_weights:
        ctx4 = _synop_sdpa(q4, k4, v4, merged_mask_s, False, 0.0, bool(is_causal), None, torch)
    else:
        q32, k32, v32 = q4.cast("float32"), k4.cast("float32"), v4.cast("float32")
        sc_t = _synop_scalar_tensor(1.0 / math.sqrt(D), q32)
        scores = _compute.binary_broadcast(_synop_matmul(q32, k32.transpose(-2, -1)), sc_t, "mul")
        if is_causal and merged_mask_s is None:
            mvals = [0.0 if j <= i else float("-inf") for i in range(L) for j in range(S)]
            scores = _compute.binary_broadcast(
                scores, SynopTensor.from_list(mvals, [1, 1, L, S], device=str(scores.device)), "add"
            )
        if merged_mask_s is not None:
            scores = _compute.binary_broadcast(scores, merged_mask_s.cast("float32"), "add")
        probs = _compute.softmax(scores)
        ctx4 = _synop_matmul(probs, v32)
        w_out = probs.mean(1, False) if average_attn_weights else probs
        attn_weights_pt = _synop_to_pt(w_out, torch, target_dtype=q_dt)
        if not is_batched:
            attn_weights_pt = attn_weights_pt.squeeze(0)

    ctx_lbe = ctx4.permute([2, 0, 1, 3]).contiguous().reshape([L, B, E])
    ow_s = _pt_to_synop(out_proj_weight, torch)[0]
    ob_s = _pt_to_synop(out_proj_bias, torch)[0] if out_proj_bias is not None else None
    out_pt = _synop_to_pt(_synop_linear(ctx_lbe, ow_s, ob_s), torch, target_shape=(L, B, E), target_dtype=q_dt)
    if not is_batched:
        out_pt = out_pt.squeeze(1)
    return out_pt, attn_weights_pt


__all__ = [
    "_synop_batchnorm",
    "_synop_groupnorm",
    "_synop_instancenorm",
    "_synop_layernorm",
    "_synop_mha_forward",
    "_synop_norm",
    "_synop_repeat_kv",
    "_synop_rmsnorm",
    "_synop_sdpa",
    "_synop_softmax",
    "_synop_weight_norm",
]
