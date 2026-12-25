"""Differentiable SynOP Rust autograd bridges for NN layers (`synop.hf.autograd_nn`)."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.bridge import (
    _as_f32_if_needed,
    _cast_back,
    _pair,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
)
from synop.hf.ops_core import _synop_embedding, _synop_linear, _synop_matmul
from synop.hf.ops_norm_attn import _synop_layernorm, _synop_rmsnorm


def _unbroadcast_synop(g: SynopTensor, target_shape: Tuple[int, ...]) -> SynopTensor:
    """Reduces gradient `g` back to `target_shape` along broadcasted leading/unit axes in SynOP."""
    if len(target_shape) == 0:
        return g.sum(None, False)
    cur = g
    while len(cur.shape) > len(target_shape):
        cur = cur.sum(0, False)
    for axis, (gs, ts) in enumerate(zip(cur.shape, target_shape)):
        if ts == 1 and int(gs) > 1:
            cur = cur.sum(axis, True)
    return cur


def make_nn_autograd_ops(torch: Any) -> Dict[str, Any]:
    """Builds NN-layer `torch.autograd.Function` bridges executing forward & backward on SynOP Rust."""

    class _SynopLinearFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ws, _, _ = _pt_to_synop(w, torch)
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            ys = _synop_linear(xs, ws, bs)
            ctx.save_for_backward(x, w, b if b is not None else torch.empty(0))
            ctx.has_bias = b is not None
            return _synop_to_pt(ys, torch, target_shape=x_sh[:-1] + (int(w.shape[0]),), target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w, b_saved = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s, w_sh, w_dt = _pt_to_synop(w, torch)
            lead = 1
            for d in x_sh[:-1]:
                lead *= d
            in_f, out_f = int(w_sh[1]), int(w_sh[0])
            go2 = go_s.cast("float32").reshape([lead, out_f])
            x2 = x_s.cast("float32").reshape([lead, in_f])
            w2 = w_s.cast("float32")
            gx = gw = gb = None
            if ctx.needs_input_grad[0]:
                gx_s = _compute.matmul(go2, w2, False).reshape(list(x_sh))
                gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt)
            if ctx.needs_input_grad[1]:
                gw_s = _compute.matmul(go2.transpose(0, 1).contiguous(), x2, False)
                gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt)
            if ctx.has_bias and ctx.needs_input_grad[2]:
                gb_s = go2.sum(0, False)
                gb = _synop_to_pt(gb_s, torch, target_shape=(out_f,), target_dtype=b_saved.dtype)
            return gx, gw, gb

    class _SynopMatmulFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b):
            as_, _, a_dt = _pt_to_synop(a, torch)
            bs_, _, _ = _pt_to_synop(b, torch)
            ys = _synop_matmul(as_, bs_)
            ctx.save_for_backward(a, b)
            return _synop_to_pt(ys, torch, target_dtype=a_dt)

        @staticmethod
        def backward(ctx, grad_out):
            a, b = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            a_s, a_sh, a_dt = _pt_to_synop(a, torch)
            b_s, b_sh, b_dt = _pt_to_synop(b, torch)
            ga = gb = None
            if ctx.needs_input_grad[0]:
                ga_s = _unbroadcast_synop(_synop_matmul(go_s, b_s.transpose(-2, -1)), a_sh)
                ga = _synop_to_pt(ga_s, torch, target_shape=a_sh, target_dtype=a_dt)
            if ctx.needs_input_grad[1]:
                gb_s = _unbroadcast_synop(_synop_matmul(a_s.transpose(-2, -1), go_s), b_sh)
                gb = _synop_to_pt(gb_s, torch, target_shape=b_sh, target_dtype=b_dt)
            return ga, gb

    class _SynopLayerNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, normalized_shape, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ws = _pt_to_synop(w, torch)[0] if w is not None else None
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            ys = _synop_layernorm(xs, normalized_shape, ws, bs, eps)
            ctx.save_for_backward(x, w if w is not None else torch.empty(0))
            ctx.has_w = w is not None
            ctx.has_b = b is not None
            ctx.normalized_shape = tuple(int(s) for s in normalized_shape)
            ctx.eps = float(eps)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_saved = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            d = ctx.normalized_shape[-1]
            w_s = (
                _pt_to_synop(w_saved, torch)[0].cast("float32")
                if ctx.has_w
                else SynopTensor.ones([d], device=str(x_s.device))
            )
            gx_s, gw_s, gb_s = _compute.layernorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, ctx.eps)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_saved.shape, target_dtype=w_saved.dtype) if (ctx.has_w and ctx.needs_input_grad[1]) else None
            gb = _synop_to_pt(gb_s, torch, target_shape=(d,), target_dtype=x_dt) if (ctx.has_b and ctx.needs_input_grad[2]) else None
            return gx, gw, gb, None, None

    class _SynopRmsNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, normalized_shape, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ws = _pt_to_synop(w, torch)[0] if w is not None else None
            ys = _synop_rmsnorm(xs, normalized_shape, ws, eps)
            ctx.save_for_backward(x, w if w is not None else torch.empty(0))
            ctx.has_w = w is not None
            ctx.d = int(normalized_shape[-1])
            ctx.eps = 1e-6 if eps is None else float(eps)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_saved = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s = (
                _pt_to_synop(w_saved, torch)[0].cast("float32")
                if ctx.has_w
                else SynopTensor.ones([ctx.d], device=str(x_s.device))
            )
            gx_s, gw_s = _compute.rmsnorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, ctx.eps)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_saved.shape, target_dtype=w_saved.dtype) if (ctx.has_w and ctx.needs_input_grad[1]) else None
            return gx, gw, None, None

    class _SynopEmbeddingFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, indices, weight, padding_idx):
            is_, _, _ = _pt_to_synop(indices, torch)
            ws, _, w_dt = _pt_to_synop(weight, torch)
            ys = _synop_embedding(is_, ws, padding_idx)
            ctx.save_for_backward(indices)
            ctx.vocab = int(weight.shape[0])
            ctx.w_shape = tuple(int(d) for d in weight.shape)
            ctx.w_dtype = w_dt
            return _synop_to_pt(
                ys,
                torch,
                target_shape=tuple(int(d) for d in indices.shape) + (int(weight.shape[1]),),
                target_dtype=w_dt,
            )

        @staticmethod
        def backward(ctx, grad_out):
            (indices,) = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            i_s, _, _ = _pt_to_synop(indices, torch)
            flat_n = 1
            for d in i_s.shape:
                flat_n *= int(d)
            gw_s = _compute.embedding_bwd(go_s.cast("float32"), i_s.reshape([flat_n]).cast("uint32"), ctx.vocab)
            return None, _synop_to_pt(gw_s, torch, target_shape=ctx.w_shape, target_dtype=ctx.w_dtype), None

    class _SynopConv1dFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, stride, padding, dilation, groups):
            xs, _, x_dt = _pt_to_synop(x, torch)
            ws, _, _ = _pt_to_synop(w, torch)
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
            ys = _cast_back(
                _compute.conv1d(
                    x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None,
                    int(stride), int(padding), int(dilation), int(groups),
                ),
                x_orig,
            )
            ctx.save_for_backward(x, w, b if b is not None else torch.empty(0))
            ctx.has_bias = b is not None
            ctx.params = (int(stride), int(padding), int(dilation), int(groups))
            return _synop_to_pt(ys, torch, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w, b_saved = ctx.saved_tensors
            st, pd, dl, groups = ctx.params
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s, w_sh, w_dt = _pt_to_synop(w, torch)
            gx_s, gw_s, gb_s = _compute.conv1d_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s.cast("float32"), st, pd, dl, groups)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt) if ctx.needs_input_grad[1] else None
            gb = _synop_to_pt(gb_s, torch, target_shape=b_saved.shape, target_dtype=b_saved.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
            return gx, gw, gb, None, None, None, None

    class _SynopConv2dFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, b, stride, padding, dilation, groups):
            xs, _, x_dt = _pt_to_synop(x, torch)
            ws, _, _ = _pt_to_synop(w, torch)
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            st, pd, dl = _pair(stride), _pair(padding), _pair(dilation)
            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
            ys = _cast_back(
                _compute.conv2d(
                    x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None,
                    st, pd, dl, int(groups),
                ),
                x_orig,
            )
            ctx.save_for_backward(x, w, b if b is not None else torch.empty(0))
            ctx.has_bias = b is not None
            ctx.params = (st, pd, dl, int(groups))
            return _synop_to_pt(ys, torch, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w, b_saved = ctx.saved_tensors
            st, pd, dl, groups = ctx.params
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s, w_sh, w_dt = _pt_to_synop(w, torch)
            gx_s, gw_s, gb_s = _compute.conv2d_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s.cast("float32"), st, pd, dl, groups)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt) if ctx.needs_input_grad[1] else None
            gb = _synop_to_pt(gb_s, torch, target_shape=b_saved.shape, target_dtype=b_saved.dtype) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
            return gx, gw, gb, None, None, None, None

    class _SynopCrossEntropyFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, logits, target, ignore_index, label_smoothing, reduction):
            ls, l_sh, l_dt = _pt_to_synop(logits, torch)
            sentinel = int(l_sh[1])
            tgt_mapped = torch.where(target == int(ignore_index), torch.full_like(target, sentinel), target)
            ts = _pt_to_synop(tgt_mapped, torch)[0].cast("uint32")
            loss_val, dlogits_s = _compute.cross_entropy_ex_fwd_bwd(
                ls.cast("float32"), ts, sentinel, float(label_smoothing), str(reduction)
            )
            ctx.save_for_backward(_synop_to_pt(dlogits_s, torch, target_shape=l_sh, target_dtype=l_dt))
            ctx.l_sh = l_sh
            ctx.l_dt = l_dt
            return _synop_to_pt(_synop_scalar_tensor(float(loss_val), ls), torch, target_shape=(), target_dtype=l_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (dlogits_pt,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None
            dl_s = _pt_to_synop(dlogits_pt, torch)[0].cast("float32")
            go_s = _pt_to_synop(grad_out, torch)[0].cast("float32")
            gx_s = _compute.binary_broadcast(dl_s, go_s, "mul")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.l_sh, target_dtype=ctx.l_dt), None, None, None, None

    return {
        "linear": _SynopLinearFn,
        "matmul": _SynopMatmulFn,
        "layernorm": _SynopLayerNormFn,
        "rmsnorm": _SynopRmsNormFn,
        "embedding": _SynopEmbeddingFn,
        "conv1d": _SynopConv1dFn,
        "conv2d": _SynopConv2dFn,
        "cross_entropy": _SynopCrossEntropyFn,
    }


__all__ = ["_unbroadcast_synop", "make_nn_autograd_ops"]
