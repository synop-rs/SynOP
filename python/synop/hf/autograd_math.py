"""Differentiable SynOP Rust autograd bridges for math, softmax, norm, and SDPA (`synop.hf.autograd_math`)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional

from synop import _core
from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.autograd_nn import _unbroadcast_synop, make_nn_autograd_ops
from synop.hf.bridge import (
    _as_f32_if_needed,
    _cast_back,
    _norm_dim,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
)
from synop.hf.ops_core import (
    _synop_activation,
    _synop_binary,
    _synop_matmul,
    _synop_reduce,
    _synop_unary,
)
from synop.hf.ops_norm_attn import _synop_repeat_kv, _synop_sdpa, _synop_softmax


def make_math_autograd_ops(torch: Any) -> Dict[str, Any]:
    """Builds math/activation/reduction/softmax/SDPA `torch.autograd.Function` bridges."""

    class _SynopActivationFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, kind, alpha):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ys = _synop_activation(xs, kind, alpha)
            ctx.save_for_backward(x)
            ctx.kind = kind
            ctx.alpha = float(alpha)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            gx_s = _compute.activation_bwd(go_s.cast("float32"), x_s.cast("float32"), ctx.kind, ctx.alpha)
            return _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt), None, None

    class _SynopUnaryFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, op, p1, p2):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ys = _synop_unary(xs, op, p1, p2)
            ctx.save_for_backward(x)
            ctx.op = op
            ctx.p1 = float(p1)
            ctx.p2 = float(p2)
            return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (x,) = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            x_s, x_sh, x_dt = _pt_to_synop(x, torch)
            gx_s = _compute.unary_math_bwd(go_s.cast("float32"), x_s.cast("float32"), ctx.op, ctx.p1, ctx.p2)
            return _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt), None, None, None

    class _SynopBinaryFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b, op, a_scalar, b_scalar):
            ctx.op = op
            ctx.a_scalar = a_scalar
            ctx.b_scalar = b_scalar
            if a is not None and b is not None:
                out_dt = torch.promote_types(a.dtype, b.dtype)
                dev = a.device if a.is_floating_point() else b.device
                a_d = a.to(device=dev, dtype=out_dt) if (a.device != dev or a.dtype != out_dt) else a
                b_d = b.to(device=dev, dtype=out_dt) if (b.device != dev or b.dtype != out_dt) else b
                as_, a_sh, _ = _pt_to_synop(a_d, torch)
                bs_, b_sh, _ = _pt_to_synop(b_d, torch)
                ys = _synop_binary(as_, bs_, op)
                ctx.save_for_backward(a_d, b_d)
                ctx.a_sh, ctx.b_sh = a_sh, b_sh
                ctx.a_dt, ctx.b_dt = a.dtype, b.dtype
                out_sh = () if (len(a_sh) == 0 and len(b_sh) == 0) else None
                return _synop_to_pt(ys, torch, target_shape=out_sh, target_dtype=out_dt)
            if a is not None:
                as_, a_sh, a_dt = _pt_to_synop(a, torch)
                ys = _synop_binary(as_, _synop_scalar_tensor(float(b_scalar), as_), op)
                ctx.save_for_backward(a, torch.empty(0))
                ctx.a_sh, ctx.b_sh = a_sh, ()
                ctx.a_dt, ctx.b_dt = a_dt, a_dt
                return _synop_to_pt(ys, torch, target_shape=a_sh, target_dtype=a_dt)
            bs_, b_sh, b_dt = _pt_to_synop(b, torch)
            ys = _synop_binary(_synop_scalar_tensor(float(a_scalar), bs_), bs_, op)
            ctx.save_for_backward(torch.empty(0), b)
            ctx.a_sh, ctx.b_sh = (), b_sh
            ctx.a_dt, ctx.b_dt = b_dt, b_dt
            return _synop_to_pt(ys, torch, target_shape=b_sh, target_dtype=b_dt)

        @staticmethod
        def backward(ctx, grad_out):
            a_sv, b_sv = ctx.saved_tensors
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            op = ctx.op
            ga = gb = None

            if ctx.a_scalar is None and ctx.b_scalar is None:
                a_s = _pt_to_synop(a_sv, torch)[0].cast("float32")
                b_s = _pt_to_synop(b_sv, torch)[0].cast("float32")
                if ctx.needs_input_grad[0]:
                    if op in ("add", "sub"):
                        ga_s = go32
                    elif op == "mul":
                        ga_s = _compute.binary_broadcast(go32, b_s, "mul")
                    else:
                        ga_s = _compute.binary_broadcast(go32, b_s, "div")
                    ga = _synop_to_pt(_unbroadcast_synop(ga_s, ctx.a_sh), torch, target_shape=ctx.a_sh, target_dtype=ctx.a_dt)
                if ctx.needs_input_grad[1]:
                    if op == "add":
                        gb_s = go32
                    elif op == "sub":
                        gb_s = _compute.unary_math(go32, "neg", 0.0, 0.0)
                    elif op == "mul":
                        gb_s = _compute.binary_broadcast(go32, a_s, "mul")
                    else:
                        b2 = _compute.binary_broadcast(b_s, b_s, "mul")
                        gb_s = _compute.unary_math(_compute.binary_broadcast(_compute.binary_broadcast(go32, a_s, "mul"), b2, "div"), "neg", 0.0, 0.0)
                    gb = _synop_to_pt(_unbroadcast_synop(gb_s, ctx.b_sh), torch, target_shape=ctx.b_sh, target_dtype=ctx.b_dt)
                return ga, gb, None, None, None

            if ctx.b_scalar is not None:
                sc = _synop_scalar_tensor(float(ctx.b_scalar), go32)
                if ctx.needs_input_grad[0]:
                    ga_s = go32 if op in ("add", "sub") else _compute.binary_broadcast(go32, sc, "mul" if op == "mul" else "div")
                    ga = _synop_to_pt(ga_s, torch, target_shape=ctx.a_sh, target_dtype=ctx.a_dt)
                return ga, None, None, None, None

            sc = _synop_scalar_tensor(float(ctx.a_scalar), go32)
            if ctx.needs_input_grad[1]:
                if op == "add":
                    gb_s = go32
                elif op == "sub":
                    gb_s = _compute.unary_math(go32, "neg", 0.0, 0.0)
                elif op == "mul":
                    gb_s = _compute.binary_broadcast(go32, sc, "mul")
                else:
                    b_s = _pt_to_synop(b_sv, torch)[0].cast("float32")
                    b2 = _compute.binary_broadcast(b_s, b_s, "mul")
                    gb_s = _compute.unary_math(_compute.binary_broadcast(_compute.binary_broadcast(go32, sc, "mul"), b2, "div"), "neg", 0.0, 0.0)
                gb = _synop_to_pt(gb_s, torch, target_shape=ctx.b_sh, target_dtype=ctx.b_dt)
            return None, gb, None, None, None

    class _SynopReduceFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, rkind, dim, keepdim, out_dt):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ys = _synop_reduce(xs, rkind, dim, keepdim)
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            ctx.rkind = rkind
            ctx.dim = dim
            t_sh = () if (dim is None and not keepdim) else None
            return _synop_to_pt(ys, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            x_sh = list(ctx.x_sh)
            rank = len(x_sh)
            if ctx.dim is None:
                bcast_sh = [1] * rank
                count = 1
                for d in x_sh:
                    count *= d
            else:
                dims = [ctx.dim] if isinstance(ctx.dim, int) else list(ctx.dim)
                norm_dims = sorted({_norm_dim(int(d), rank) for d in dims})
                bcast_sh = list(x_sh)
                count = 1
                for d in norm_dims:
                    count *= x_sh[d]
                    bcast_sh[d] = 1
            gx_s = go32.reshape(bcast_sh).expand(x_sh).contiguous()
            if ctx.rkind == "mean" and count > 1:
                gx_s = _compute.binary_broadcast(gx_s, _synop_scalar_tensor(1.0 / float(count), gx_s), "mul")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None, None

    class _SynopNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dim, keepdim, out_dt):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            x32 = xs.cast("float32")
            y32 = _compute.unary_math(_synop_reduce(_compute.binary_broadcast(x32, x32, "mul"), "sum", dim, keepdim), "sqrt", 0.0, 0.0)
            t_sh = () if (dim is None and not keepdim) else None
            y_pt = _synop_to_pt(y32, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
            ctx.save_for_backward(x, y_pt)
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            ctx.dim = dim
            return y_pt

        @staticmethod
        def backward(ctx, grad_out):
            x, y = ctx.saved_tensors
            go_s = _pt_to_synop(grad_out, torch)[0].cast("float32")
            x_s = _pt_to_synop(x, torch)[0].cast("float32")
            y_s = _pt_to_synop(y, torch)[0].cast("float32")
            x_sh = list(ctx.x_sh)
            rank = len(x_sh)
            if ctx.dim is None:
                bcast_sh = [1] * rank
            else:
                dims = [ctx.dim] if isinstance(ctx.dim, int) else list(ctx.dim)
                bcast_sh = list(x_sh)
                for d in sorted({_norm_dim(int(d), rank) for d in dims}):
                    bcast_sh[d] = 1
            go_b = go_s.reshape(bcast_sh)
            y_b = _compute.unary_math(y_s.reshape(bcast_sh), "clamp", 1e-12, 3.4028234e38)
            gx_s = _compute.binary_broadcast(_compute.binary_broadcast(go_b, x_s, "mul"), y_b, "div")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None

    class _SynopSoftmaxFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dim, log_mode, out_dt):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            out = _synop_to_pt(_synop_softmax(xs, dim, log_mode=log_mode), torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
            ctx.save_for_backward(out)
            ctx.dim = dim
            ctx.log_mode = bool(log_mode)
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            return out

        @staticmethod
        def backward(ctx, grad_out):
            (y,) = ctx.saved_tensors
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            y32 = _pt_to_synop(y, torch)[0].cast("float32")
            rank = len(ctx.x_sh)
            d = rank - 1 if ctx.dim is None else _norm_dim(int(ctx.dim), rank)
            if d != rank - 1:
                perm = list(range(rank))
                perm[d], perm[rank - 1] = perm[rank - 1], perm[d]
                go32 = go32.permute(perm).contiguous()
                y32 = y32.permute(perm).contiguous()
            gx_s = _compute.log_softmax_bwd(go32, y32) if ctx.log_mode else _compute.softmax_bwd(go32, y32)
            if d != rank - 1:
                gx_s = gx_s.permute(perm).contiguous()
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None

    class _SynopSdpaFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, q, k, v, attn_mask, is_causal, scale):
            qs, q_sh, q_dt = _pt_to_synop(q, torch)
            ks, _, _ = _pt_to_synop(k, torch)
            vs, _, _ = _pt_to_synop(v, torch)
            ms = _pt_to_synop(attn_mask, torch)[0] if attn_mask is not None else None
            m_bool = attn_mask.dtype == torch.bool if attn_mask is not None else False
            qd, kd, vd = [int(x) for x in qs.shape], [int(x) for x in ks.shape], [int(x) for x in vs.shape]
            out_sh = q_sh[:-1] + (vd[-1],)
            default_scale = 1.0 / math.sqrt(qd[3]) if len(qd) == 4 and qd[3] > 0 else 0.0
            is_default_scale = scale is None or abs(float(scale) - default_scale) <= 1e-6
            use_flash = len(qd) == 4 and ms is None and is_default_scale and qd[3] <= 256 and qd[3] == kd[3] == vd[3] and qd[1] % kd[1] == 0
            if use_flash:
                q32, _ = _as_f32_if_needed(qs, allow_half=False)
                out_s, lse_s = _compute.sdpa(q32, ks.cast("float32"), vs.cast("float32"), bool(is_causal))
                out_pt = _synop_to_pt(out_s, torch, target_shape=out_sh, target_dtype=q_dt)
                ctx.save_for_backward(q, k, v, out_pt, _synop_to_pt(lse_s, torch))
                ctx.use_flash = True
                ctx.is_causal = bool(is_causal)
                ctx.scale = scale
                ctx.has_mask = False
                return out_pt

            out_pt = _synop_to_pt(
                _synop_sdpa(qs, ks, vs, ms, m_bool, 0.0, bool(is_causal), scale, torch),
                torch,
                target_shape=out_sh,
                target_dtype=q_dt,
            )
            ctx.save_for_backward(q, k, v, attn_mask if attn_mask is not None else torch.empty(0))
            ctx.use_flash = False
            ctx.is_causal = bool(is_causal)
            ctx.scale = scale
            ctx.has_mask = attn_mask is not None
            ctx.m_bool = m_bool
            return out_pt

        @staticmethod
        def backward(ctx, grad_out):
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            if ctx.use_flash:
                q, k, v, out_pt, lse_pt = ctx.saved_tensors
                q_s, q_sh, q_dt = _pt_to_synop(q, torch)
                k_s, k_sh, k_dt = _pt_to_synop(k, torch)
                v_s, v_sh, v_dt = _pt_to_synop(v, torch)
                o_s = _pt_to_synop(out_pt, torch)[0].cast("float32")
                l_s = _pt_to_synop(lse_pt, torch)[0].cast("float32")
                dq_s, dk_s, dv_s = _compute.sdpa_bwd(
                    go32, q_s.cast("float32"), k_s.cast("float32"), v_s.cast("float32"),
                    o_s, l_s, ctx.is_causal,
                )
                return (
                    _synop_to_pt(dq_s, torch, target_shape=q_sh, target_dtype=q_dt),
                    _synop_to_pt(dk_s, torch, target_shape=k_sh, target_dtype=k_dt),
                    _synop_to_pt(dv_s, torch, target_shape=v_sh, target_dtype=v_dt),
                    None, None, None,
                )

            q, k, v, mask_sv = ctx.saved_tensors
            q_s, q_sh, q_dt = _pt_to_synop(q, torch)
            k_s, k_sh, k_dt = _pt_to_synop(k, torch)
            v_s, v_sh, v_dt = _pt_to_synop(v, torch)
            q32, k32, v32 = q_s.cast("float32"), k_s.cast("float32"), v_s.cast("float32")
            b, hq, sq, d = [int(x) for x in q_sh]
            hkv, sk, dv = int(k_sh[1]), int(k_sh[2]), int(v_sh[3])
            rep = hq // hkv if hq != hkv else 1
            k_rep, v_rep = _synop_repeat_kv(k32, rep), _synop_repeat_kv(v32, rep)
            sc = (1.0 / math.sqrt(d)) if ctx.scale is None else float(ctx.scale)
            sc_t = _synop_scalar_tensor(sc, q32)
            scores = _compute.binary_broadcast(_synop_matmul(q32, k_rep.transpose(-2, -1)), sc_t, "mul")
            if ctx.is_causal and not ctx.has_mask:
                mvals = [0.0 if j <= i else float("-inf") for i in range(sq) for j in range(sk)]
                scores = _compute.binary_broadcast(scores, SynopTensor.from_list(mvals, [1, 1, sq, sk], device=str(scores.device)), "add")
            if ctx.has_mask:
                ms = _pt_to_synop(mask_sv, torch)[0]
                if ctx.m_bool:
                    msh = [int(x) for x in ms.shape]
                    msh = [1] * (4 - len(msh)) + msh
                    m_exp = ms.reshape(msh).expand([b, hq, sq, sk]).contiguous()
                    ninf = SynopTensor.from_list([float("-inf")], [1], device=str(scores.device)).expand([b, hq, sq, sk]).contiguous()
                    scores = _compute.where_select(m_exp, scores, ninf)
                else:
                    scores = _compute.binary_broadcast(scores, ms.cast("float32"), "add")
            probs = _compute.softmax(scores)
            dv_rep = _synop_matmul(probs.transpose(-2, -1), go32)
            dp = _synop_matmul(go32, v_rep.transpose(-2, -1))
            ds = _compute.binary_broadcast(_compute.softmax_bwd(dp, probs), sc_t, "mul")
            dq_s = _synop_matmul(ds, k_rep)
            dk_rep = _synop_matmul(ds.transpose(-2, -1), q32)
            if rep > 1:
                dk_s = dk_rep.reshape([b, hkv, rep, sk, d]).sum(2, False)
                dv_s = dv_rep.reshape([b, hkv, rep, sk, dv]).sum(2, False)
            else:
                dk_s, dv_s = dk_rep, dv_rep
            return (
                _synop_to_pt(dq_s, torch, target_shape=q_sh, target_dtype=q_dt),
                _synop_to_pt(dk_s, torch, target_shape=k_sh, target_dtype=k_dt),
                _synop_to_pt(dv_s, torch, target_shape=v_sh, target_dtype=v_dt),
                None, None, None,
            )

    class _SynopPadFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, p_ints, val):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ctx.p_ints = list(p_ints)
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            ys = _core.pad(xs.cast("float32"), list(p_ints), float(val))
            return _synop_to_pt(ys, torch, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            cur = grad_out
            for i in range(len(ctx.p_ints) // 2):
                pl, pr = ctx.p_ints[2 * i], ctx.p_ints[2 * i + 1]
                axis = cur.ndim - 1 - i
                cur = cur.narrow(axis, pl, int(cur.shape[axis]) - pl - pr)
            return cur.contiguous(), None, None

    class _SynopInterpolate2dFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, out_hw, mode, align_corners):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ctx.in_dims = [int(d) for d in x_sh]
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            ctx.mode = str(mode)
            ctx.align_corners = bool(align_corners)
            ys = _compute.interpolate_2d(xs.cast("float32"), list(out_hw), ctx.mode, ctx.align_corners)
            return _synop_to_pt(ys, torch, target_dtype=x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            gx_s = _compute.interpolate_2d_bwd(go32, ctx.in_dims, ctx.mode, ctx.align_corners)
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None

    class _SynopInplaceBinaryFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, a, b, op, b_scalar):
            ctx.op = op
            ctx.b_scalar = b_scalar
            a_old = a.detach().clone() if op in ("mul", "div") else torch.empty(0)
            as_, a_sh, a_dt = _pt_to_synop(a.detach(), torch)
            if b is not None:
                b_d = b.detach().to(device=a.device, dtype=a_dt) if (b.device != a.device or b.dtype != a_dt) else b.detach()
                bs_, b_sh, _ = _pt_to_synop(b_d, torch)
                ys = _synop_binary(as_, bs_, op)
                ctx.save_for_backward(a_old, b_d if op in ("mul", "div") else torch.empty(0))
                ctx.a_sh, ctx.b_sh = a_sh, b_sh
                ctx.a_dt, ctx.b_dt = a_dt, b.dtype
            else:
                ys = _synop_binary(as_, _synop_scalar_tensor(float(b_scalar), as_), op)
                ctx.save_for_backward(a_old, torch.empty(0))
                ctx.a_sh, ctx.b_sh = a_sh, ()
                ctx.a_dt, ctx.b_dt = a_dt, a_dt
            out_pt = _synop_to_pt(ys, torch, target_shape=a_sh, target_dtype=a_dt)
            a.detach().copy_(out_pt)
            ctx.mark_dirty(a)
            return a

        @staticmethod
        def backward(ctx, grad_out):
            a_old, b_sv = ctx.saved_tensors
            go32 = _pt_to_synop(grad_out, torch)[0].cast("float32")
            op = ctx.op
            ga = gb = None
            if ctx.b_scalar is None:
                if ctx.needs_input_grad[0]:
                    if op in ("add", "sub"):
                        ga_s = go32
                    elif op == "mul":
                        ga_s = _compute.binary_broadcast(go32, _pt_to_synop(b_sv, torch)[0].cast("float32"), "mul")
                    else:
                        ga_s = _compute.binary_broadcast(go32, _pt_to_synop(b_sv, torch)[0].cast("float32"), "div")
                    ga = _synop_to_pt(_unbroadcast_synop(ga_s, ctx.a_sh), torch, target_shape=ctx.a_sh, target_dtype=ctx.a_dt)
                if ctx.needs_input_grad[1]:
                    if op == "add":
                        gb_s = go32
                    elif op == "sub":
                        gb_s = _compute.unary_math(go32, "neg", 0.0, 0.0)
                    elif op == "mul":
                        gb_s = _compute.binary_broadcast(go32, _pt_to_synop(a_old, torch)[0].cast("float32"), "mul")
                    else:
                        a_s = _pt_to_synop(a_old, torch)[0].cast("float32")
                        b_s = _pt_to_synop(b_sv, torch)[0].cast("float32")
                        b2 = _compute.binary_broadcast(b_s, b_s, "mul")
                        gb_s = _compute.unary_math(_compute.binary_broadcast(_compute.binary_broadcast(go32, a_s, "mul"), b2, "div"), "neg", 0.0, 0.0)
                    gb = _synop_to_pt(_unbroadcast_synop(gb_s, ctx.b_sh), torch, target_shape=ctx.b_sh, target_dtype=ctx.b_dt)
                return ga, gb, None, None
            if ctx.needs_input_grad[0]:
                sc = _synop_scalar_tensor(float(ctx.b_scalar), go32)
                ga_s = go32 if op in ("add", "sub") else _compute.binary_broadcast(go32, sc, "mul" if op == "mul" else "div")
                ga = _synop_to_pt(ga_s, torch, target_shape=ctx.a_sh, target_dtype=ctx.a_dt)
            return ga, None, None, None

    class _SynopInplaceUnaryActFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, cat, op_k, p1, p2):
            x_old = x.detach().clone()
            xs, x_sh, x_dt = _pt_to_synop(x_old, torch)
            ys = _synop_activation(xs, op_k, p1) if cat == "act" else _synop_unary(xs, op_k, p1, p2)
            out_pt = _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
            x.detach().copy_(out_pt)
            ctx.mark_dirty(x)
            ctx.save_for_backward(x_old)
            ctx.cat, ctx.op_k, ctx.p1, ctx.p2 = cat, op_k, float(p1), float(p2)
            ctx.x_sh, ctx.x_dt = x_sh, x_dt
            return x

        @staticmethod
        def backward(ctx, grad_out):
            (x_old,) = ctx.saved_tensors
            go_s = _pt_to_synop(grad_out, torch)[0].cast("float32")
            x_s = _pt_to_synop(x_old, torch)[0].cast("float32")
            gx_s = (
                _compute.activation_bwd(go_s, x_s, ctx.op_k, ctx.p1)
                if ctx.cat == "act"
                else _compute.unary_math_bwd(go_s, x_s, ctx.op_k, ctx.p1, ctx.p2)
            )
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None, None

    class _SynopIndexAddFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, self_t, dim, index, source, alpha, inplace):
            d = _norm_dim(int(dim), self_t.ndim)
            ctx.dim = d
            ctx.alpha = float(alpha)
            ctx.save_for_backward(index)
            ctx.src_dt = source.dtype
            if index.numel() == 0 or source.numel() == 0:
                if inplace:
                    ctx.mark_dirty(self_t)
                    return self_t
                return self_t.clone()
            src_cast = source.detach().to(device=self_t.device, dtype=self_t.dtype)
            idx_dev = index.detach().to(device=self_t.device)
            src_sh = [int(v) for v in src_cast.shape]
            idx_view = [1] * len(src_sh)
            idx_view[d] = int(idx_dev.shape[0])
            idx_exp = idx_dev.reshape(idx_view).expand(src_sh).contiguous()
            xs, x_sh, x_dt = _pt_to_synop(self_t.detach(), torch)
            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
            src32 = _pt_to_synop(src_cast, torch)[0].cast("float32")
            if float(alpha) != 1.0:
                src32 = _compute.binary_broadcast(src32, _synop_scalar_tensor(float(alpha), src32), "mul")
            delta = _compute.scatter_add_dim([int(v) for v in x_sh], d, _pt_to_synop(idx_exp, torch)[0].cast("uint32"), src32)
            res = _synop_to_pt(_cast_back(_compute.binary_broadcast(x32, delta, "add"), x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
            if inplace:
                self_t.detach().copy_(res)
                ctx.mark_dirty(self_t)
                return self_t
            return res

        @staticmethod
        def backward(ctx, grad_out):
            (index,) = ctx.saved_tensors
            g_self = grad_out if ctx.needs_input_grad[0] else None
            g_src = None
            if ctx.needs_input_grad[3]:
                sel = grad_out.index_select(ctx.dim, index.to(device=grad_out.device))
                if ctx.alpha != 1.0:
                    s_s, s_sh, _ = _pt_to_synop(sel, torch)
                    sel = _synop_to_pt(_synop_binary(s_s, _synop_scalar_tensor(ctx.alpha, s_s), "mul"), torch, target_shape=s_sh, target_dtype=ctx.src_dt)
                else:
                    sel = sel.to(dtype=ctx.src_dt)
                g_src = sel
            return g_self, None, None, g_src, None, None

    class _SynopScatterAddFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, self_t, dim, index, source, inplace):
            d = _norm_dim(int(dim), self_t.ndim)
            ctx.dim = d
            ctx.save_for_backward(index)
            ctx.src_dt = source.dtype
            if index.numel() == 0 or source.numel() == 0:
                if inplace:
                    ctx.mark_dirty(self_t)
                    return self_t
                return self_t.clone()
            src_cast = source.detach().to(device=self_t.device, dtype=self_t.dtype)
            idx_dev = index.detach().to(device=self_t.device)
            xs, x_sh, x_dt = _pt_to_synop(self_t.detach(), torch)
            x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
            delta = _compute.scatter_add_dim([int(v) for v in x_sh], d, _pt_to_synop(idx_dev, torch)[0].cast("uint32"), _pt_to_synop(src_cast, torch)[0].cast("float32"))
            res = _synop_to_pt(_cast_back(_compute.binary_broadcast(x32, delta, "add"), x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
            if inplace:
                self_t.detach().copy_(res)
                ctx.mark_dirty(self_t)
                return self_t
            return res

        @staticmethod
        def backward(ctx, grad_out):
            (index,) = ctx.saved_tensors
            g_self = grad_out if ctx.needs_input_grad[0] else None
            g_src = grad_out.gather(ctx.dim, index.to(device=grad_out.device)).to(dtype=ctx.src_dt) if ctx.needs_input_grad[3] else None
            return g_self, None, None, g_src, None

    return {
        "activation": _SynopActivationFn,
        "unary": _SynopUnaryFn,
        "binary": _SynopBinaryFn,
        "inplace_binary": _SynopInplaceBinaryFn,
        "inplace_unary_act": _SynopInplaceUnaryActFn,
        "index_add": _SynopIndexAddFn,
        "scatter_add": _SynopScatterAddFn,
        "reduce": _SynopReduceFn,
        "norm": _SynopNormFn,
        "softmax": _SynopSoftmaxFn,
        "sdpa": _SynopSdpaFn,
        "pad": _SynopPadFn,
        "interpolate2d": _SynopInterpolate2dFn,
    }


def make_autograd_ops(torch: Any, helpers: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Builds the full dictionary of differentiable SynOP Rust `torch.autograd.Function` bridges."""
    ops = make_nn_autograd_ops(torch)
    ops.update(make_math_autograd_ops(torch))
    return ops


__all__ = ["make_autograd_ops", "make_math_autograd_ops"]
