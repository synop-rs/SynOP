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
            x32 = xs.cast("float32")
            ws = _pt_to_synop(w, torch)[0] if w is not None else None
            bs = _pt_to_synop(b, torch)[0] if b is not None else None
            ys = _synop_layernorm(xs, normalized_shape, ws, bs, eps)
            last_dim = len(x_sh) - 1
            mean_s = x32.mean(last_dim, False)
            diff = _compute.binary_broadcast(x32, mean_s.reshape(list(x_sh[:-1]) + [1]), "sub")
            var_s = _compute.binary_broadcast(diff, diff, "mul").mean(last_dim, False)
            rstd_s = _compute.unary_math(_compute.binary_broadcast(var_s, _synop_scalar_tensor(float(eps), var_s), "add"), "rsqrt", 0.0, 0.0)
            ctx.save_for_backward(
                x,
                w if w is not None else torch.empty(0),
                _synop_to_pt(mean_s, torch),
                _synop_to_pt(rstd_s, torch),
            )
            ctx.has_w = w is not None
            ctx.has_b = b is not None
            ctx.normalized_shape = tuple(int(s) for s in normalized_shape)
            ctx.eps = float(eps)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_saved, mean_pt, rstd_pt = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            d = ctx.normalized_shape[-1]
            w_s = (
                _pt_to_synop(w_saved, torch)[0].cast("float32")
                if ctx.has_w
                else SynopTensor.ones([d], device=str(x_s.device))
            )
            m_s = _pt_to_synop(mean_pt, torch)[0].cast("float32")
            r_s = _pt_to_synop(rstd_pt, torch)[0].cast("float32")
            gx_s, gw_s, gb_s = _compute.layernorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, m_s, r_s)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_saved.shape, target_dtype=w_saved.dtype) if (ctx.has_w and ctx.needs_input_grad[1]) else None
            gb = _synop_to_pt(gb_s, torch, target_shape=(d,), target_dtype=x_dt) if (ctx.has_b and ctx.needs_input_grad[2]) else None
            return gx, gw, gb, None, None

    class _SynopRmsNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, w, normalized_shape, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            x32 = xs.cast("float32")
            ws = _pt_to_synop(w, torch)[0] if w is not None else None
            eps_f = 1e-6 if eps is None else float(eps)
            ys = _synop_rmsnorm(xs, normalized_shape, ws, eps_f)
            ms_s = _compute.binary_broadcast(x32, x32, "mul").mean(len(x_sh) - 1, False)
            rstd_s = _compute.unary_math(_compute.binary_broadcast(ms_s, _synop_scalar_tensor(eps_f, ms_s), "add"), "rsqrt", 0.0, 0.0)
            ctx.save_for_backward(x, w if w is not None else torch.empty(0), _synop_to_pt(rstd_s, torch))
            ctx.has_w = w is not None
            ctx.d = int(normalized_shape[-1])
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_saved, rstd_pt = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s = (
                _pt_to_synop(w_saved, torch)[0].cast("float32")
                if ctx.has_w
                else SynopTensor.ones([ctx.d], device=str(x_s.device))
            )
            r_s = _pt_to_synop(rstd_pt, torch)[0].cast("float32")
            gx_s, gw_s = _compute.rmsnorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, r_s)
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
            gx_s, gw_s, gb_s = _compute.conv1d_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s.cast("float32"), ctx.has_bias, st, pd, dl, groups)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt) if ctx.needs_input_grad[1] else None
            gb = _synop_to_pt(gb_s, torch, target_shape=b_saved.shape, target_dtype=b_saved.dtype) if (ctx.has_bias and gb_s is not None and ctx.needs_input_grad[2]) else None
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
            gx_s, gw_s, gb_s = _compute.conv2d_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s.cast("float32"), ctx.has_bias, st, pd, dl, groups)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_sh, target_dtype=w_dt) if ctx.needs_input_grad[1] else None
            gb = _synop_to_pt(gb_s, torch, target_shape=b_saved.shape, target_dtype=b_saved.dtype) if (ctx.has_bias and gb_s is not None and ctx.needs_input_grad[2]) else None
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

    class _SynopGroupNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, num_groups, w, b, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            x32 = xs.cast("float32")
            n, c = int(x_sh[0]), int(x_sh[1])
            g = int(num_groups)
            dev = str(x32.device)
            w32 = _pt_to_synop(w, torch)[0].cast("float32") if w is not None else SynopTensor.ones([c], device=dev)
            b32 = _pt_to_synop(b, torch)[0].cast("float32") if b is not None else SynopTensor.zeros([c], device=dev)
            y32 = _compute.groupnorm(x32, w32, b32, g, float(eps))
            # Save per-group mean & rstd for exact native `groupnorm_bwd`
            sp = 1
            for d in x_sh[2:]:
                sp *= int(d)
            xg = x32.reshape([n, g, (c // g) * sp])
            mean_s = xg.mean(2, False)
            diff = _compute.binary_broadcast(xg, mean_s.reshape([n, g, 1]), "sub")
            var_s = _compute.binary_broadcast(diff, diff, "mul").mean(2, False)
            rstd_s = _compute.unary_math(_compute.binary_broadcast(var_s, _synop_scalar_tensor(float(eps), var_s), "add"), "rsqrt", 0.0, 0.0)
            ctx.save_for_backward(
                x,
                w if w is not None else torch.empty(0),
                _synop_to_pt(mean_s, torch),
                _synop_to_pt(rstd_s, torch),
            )
            ctx.has_w = w is not None
            ctx.has_b = b is not None
            ctx.num_groups = g
            ctx.c = c
            return _synop_to_pt(y32, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_sv, mean_pt, rstd_pt = ctx.saved_tensors
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s = _pt_to_synop(w_sv, torch)[0].cast("float32") if ctx.has_w else SynopTensor.ones([ctx.c], device=str(x_s.device))
            m_s = _pt_to_synop(mean_pt, torch)[0].cast("float32")
            r_s = _pt_to_synop(rstd_pt, torch)[0].cast("float32")
            gx_s, gw_s, gb_s = _compute.groupnorm_bwd(go32, x_s.cast("float32"), w_s, m_s, r_s, ctx.num_groups)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=(ctx.c,), target_dtype=w_sv.dtype) if (ctx.has_w and ctx.needs_input_grad[2]) else None
            gb = _synop_to_pt(gb_s, torch, target_shape=(ctx.c,), target_dtype=x_dt) if (ctx.has_b and ctx.needs_input_grad[3]) else None
            return gx, None, gw, gb, None

    class _SynopBatchNorm2dFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, rm, rv, w, b, training, momentum, eps):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            x32 = xs.cast("float32")
            n, c, h, w_sp = int(x_sh[0]), int(x_sh[1]), int(x_sh[2]), int(x_sh[3])
            dev = str(x32.device)
            w32 = _pt_to_synop(w, torch)[0].cast("float32") if w is not None else SynopTensor.ones([c], device=dev)
            b32 = _pt_to_synop(b, torch)[0].cast("float32") if b is not None else SynopTensor.zeros([c], device=dev)
            rm32 = _pt_to_synop(rm, torch)[0].cast("float32") if rm is not None else SynopTensor.zeros([c], device=dev)
            rv32 = _pt_to_synop(rv, torch)[0].cast("float32") if rv is not None else SynopTensor.ones([c], device=dev)
            y32, new_rm, new_rv = _compute.batchnorm2d(x32, w32, b32, rm32, rv32, bool(training), float(momentum), float(eps))
            if training and rm is not None and rv is not None:
                rm.data.copy_(_synop_to_pt(new_rm, torch, target_shape=rm.shape, target_dtype=rm.dtype))
                rv.data.copy_(_synop_to_pt(new_rv, torch, target_shape=rv.shape, target_dtype=rv.dtype))
            # Compute exact per-channel batch mean & rstd for `batchnorm2d_bwd`
            x_ch = x32.transpose(0, 1).contiguous().reshape([c, n * h * w_sp])
            sm = x_ch.mean(1, False)
            diff = _compute.binary_broadcast(x_ch, sm.reshape([c, 1]), "sub")
            var_s = _compute.binary_broadcast(diff, diff, "mul").mean(1, False)
            sr = _compute.unary_math(_compute.binary_broadcast(var_s, _synop_scalar_tensor(float(eps), var_s), "add"), "rsqrt", 0.0, 0.0)
            ctx.save_for_backward(x, w if w is not None else torch.empty(0), _synop_to_pt(sm, torch), _synop_to_pt(sr, torch))
            ctx.has_w = w is not None
            ctx.has_b = b is not None
            ctx.c = c
            return _synop_to_pt(y32, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            x, w_sv, sm_pt, sr_pt = ctx.saved_tensors
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            w_s = _pt_to_synop(w_sv, torch)[0].cast("float32") if ctx.has_w else SynopTensor.ones([ctx.c], device=str(x_s.device))
            gx_s, gw_s, gb_s = _compute.batchnorm2d_bwd(go32, x_s.cast("float32"), w_s, _pt_to_synop(sm_pt, torch)[0].cast("float32"), _pt_to_synop(sr_pt, torch)[0].cast("float32"))
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=(ctx.c,), target_dtype=w_sv.dtype) if (ctx.has_w and ctx.needs_input_grad[3]) else None
            gb = _synop_to_pt(gb_s, torch, target_shape=(ctx.c,), target_dtype=x_dt) if (ctx.has_b and ctx.needs_input_grad[4]) else None
            return gx, None, None, gw, gb, None, None, None

    class _SynopPool2dFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, kind, ks, st, pd, out_sz):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            x32 = xs.cast("float32")
            ctx.kind = kind
            ctx.in_dims = [int(d) for d in x_sh]
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            if kind == "max":
                y32, argmax = _compute.max_pool2d(x32, ks, st, pd)
                ctx.save_for_backward(_synop_to_pt(argmax, torch))
                return _synop_to_pt(y32, torch, target_dtype=x_dt)
            if kind == "avg":
                ctx.params = (ks, st or ks, pd)
                return _synop_to_pt(_compute.avg_pool2d(x32, ks, st, pd), torch, target_dtype=x_dt)
            return _synop_to_pt(_compute.adaptive_avg_pool2d(x32, out_sz), torch, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            if ctx.kind == "max":
                (argmax_pt,) = ctx.saved_tensors
                gx_s = _compute.max_pool2d_bwd(go32, _pt_to_synop(argmax_pt, torch)[0], ctx.in_dims)
            elif ctx.kind == "avg":
                ks, st, pd = ctx.params
                gx_s = _compute.avg_pool2d_bwd(go32, ks, st, pd, ctx.in_dims)
            else:
                gx_s = _compute.adaptive_avg_pool2d_bwd(go32, ctx.in_dims)
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None, None, None

    class _SynopScalarLossFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, pred, target, kind, beta, reduction):
            ps, p_sh, p_dt = _pt_to_synop(pred, torch)
            ts = _pt_to_synop(target, torch)[0]
            p32, t32 = ps.cast("float32"), ts.cast("float32")
            n_el = float(pred.numel()) if pred.numel() > 0 else 1.0
            if kind == "smooth_l1":
                val, dpred = _compute.smooth_l1_loss_fwd_bwd(p32, t32, float(beta), str(reduction))
            else:
                if kind == "mse":
                    val, dpred = _compute.mse_loss_fwd_bwd(p32, t32)
                elif kind == "l1":
                    val, dpred = _compute.l1_loss_fwd_bwd(p32, t32)
                else:
                    val, dpred = _compute.bce_with_logits_fwd_bwd(p32, t32)
                if reduction == "sum":
                    val = float(val) * n_el
                    dpred = _compute.binary_broadcast(dpred, _synop_scalar_tensor(n_el, dpred), "mul")
            ctx.save_for_backward(_synop_to_pt(dpred, torch, target_shape=p_sh, target_dtype=p_dt))
            ctx.p_sh = p_sh
            ctx.p_dt = p_dt
            return _synop_to_pt(_synop_scalar_tensor(float(val), ps), torch, target_shape=(), target_dtype=p_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (dpred_pt,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None
            dp_s = _pt_to_synop(dpred_pt, torch)[0].cast("float32")
            go_s = _pt_to_synop(grad_out, torch)[0].cast("float32")
            gx_s = _compute.binary_broadcast(dp_s, go_s, "mul")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.p_sh, target_dtype=ctx.p_dt), None, None, None, None

    class _SynopGroupedMmFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, mat_a, mat_b, offs, bias_g, out_dt):
            s_tot, n_out = int(mat_a.shape[0]), int(mat_b.shape[2])
            tgt_dt = out_dt or mat_a.dtype
            offs_list = [int(v) for v in offs.detach().cpu().tolist()]
            chunks = []
            prev = 0
            for e, end in enumerate(offs_list):
                if end > prev:
                    ye = _synop_matmul(_pt_to_synop(mat_a[prev:end], torch)[0], _pt_to_synop(mat_b[e], torch)[0])
                    if bias_g is not None:
                        ye = _compute.binary_broadcast(ye.cast("float32"), _pt_to_synop(bias_g[e], torch)[0].cast("float32"), "add")
                    chunks.append(ye)
                prev = end
            dev_s = str(_pt_to_synop(mat_b[:1], torch)[0].device)
            if prev < s_tot:
                z = SynopTensor.zeros([s_tot - prev, n_out], device=dev_s)
                chunks.append(z.cast(str(chunks[0].dtype)) if chunks else z)
            if not chunks:
                ys = SynopTensor.zeros([s_tot, n_out], device=dev_s)
            elif len(chunks) == 1:
                ys = chunks[0]
            else:
                ys = _compute.cat_dim(chunks, 0)
            ctx.save_for_backward(mat_a, mat_b)
            ctx.offs_list = offs_list
            ctx.has_bias = bias_g is not None
            ctx.bias_dt = bias_g.dtype if bias_g is not None else mat_a.dtype
            return _synop_to_pt(ys, torch, target_shape=(s_tot, n_out), target_dtype=tgt_dt)

        @staticmethod
        def backward(ctx, grad_out):
            mat_a, mat_b = ctx.saved_tensors
            s_tot, k_dim = int(mat_a.shape[0]), int(mat_a.shape[1])
            n_exp, _, n_out = [int(d) for d in mat_b.shape]
            dev_s = str(_pt_to_synop(mat_b[:1], torch)[0].device)
            ga = gb = gbias = None
            ga_chunks = [] if ctx.needs_input_grad[0] else None
            gb_chunks = [] if ctx.needs_input_grad[1] else None
            gbias_chunks = [] if (ctx.has_bias and ctx.needs_input_grad[3]) else None
            prev = 0
            for e, end in enumerate(ctx.offs_list):
                if end > prev:
                    go_e = _pt_to_synop(grad_out[prev:end], torch)[0].cast("float32")
                    if ga_chunks is not None:
                        b_e = _pt_to_synop(mat_b[e], torch)[0].cast("float32")
                        ga_chunks.append(_synop_matmul(go_e, b_e.transpose(0, 1)))
                    if gb_chunks is not None:
                        a_e = _pt_to_synop(mat_a[prev:end], torch)[0].cast("float32")
                        gb_chunks.append(_synop_matmul(a_e.transpose(0, 1), go_e).unsqueeze(0))
                    if gbias_chunks is not None:
                        gbias_chunks.append(go_e.sum(0, False).unsqueeze(0))
                else:
                    if gb_chunks is not None:
                        gb_chunks.append(SynopTensor.zeros([1, k_dim, n_out], device=dev_s))
                    if gbias_chunks is not None:
                        gbias_chunks.append(SynopTensor.zeros([1, n_out], device=dev_s))
                prev = end
            if ga_chunks is not None:
                if prev < s_tot:
                    ga_chunks.append(SynopTensor.zeros([s_tot - prev, k_dim], device=dev_s))
                ga_s = SynopTensor.zeros([s_tot, k_dim], device=dev_s) if not ga_chunks else (ga_chunks[0] if len(ga_chunks) == 1 else _compute.cat_dim(ga_chunks, 0))
                ga = _synop_to_pt(ga_s, torch, target_shape=mat_a.shape, target_dtype=mat_a.dtype)
            if gb_chunks is not None:
                gb_s = gb_chunks[0] if len(gb_chunks) == 1 else _compute.cat_dim(gb_chunks, 0)
                gb = _synop_to_pt(gb_s, torch, target_shape=(n_exp, k_dim, n_out), target_dtype=mat_b.dtype)
            if gbias_chunks is not None:
                gbs = gbias_chunks[0] if len(gbias_chunks) == 1 else _compute.cat_dim(gbias_chunks, 0)
                gbias = _synop_to_pt(gbs, torch, target_shape=(n_exp, n_out), target_dtype=ctx.bias_dt)
            return ga, gb, None, gbias, None

    return {
        "linear": _SynopLinearFn,
        "matmul": _SynopMatmulFn,
        "grouped_mm": _SynopGroupedMmFn,
        "layernorm": _SynopLayerNormFn,
        "rmsnorm": _SynopRmsNormFn,
        "groupnorm": _SynopGroupNormFn,
        "batchnorm2d": _SynopBatchNorm2dFn,
        "pool2d": _SynopPool2dFn,
        "embedding": _SynopEmbeddingFn,
        "conv1d": _SynopConv1dFn,
        "conv2d": _SynopConv2dFn,
        "cross_entropy": _SynopCrossEntropyFn,
        "scalar_loss": _SynopScalarLossFn,
    }


__all__ = ["_unbroadcast_synop", "make_nn_autograd_ops"]
