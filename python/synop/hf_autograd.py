"""Differentiable SynOP Rust Autograd Bridges for `SynopTorchDispatchMode` (`synop.hf_autograd`).

Provides `torch.autograd.Function` wrappers whose forward AND backward execute on SynOP's native
Rust `_core.compute` kernels (`matmul`, `conv1d_bwd`, `conv2d_bwd`, `layernorm_bwd`, `rmsnorm_bwd`,
`activation_bwd`, `unary_math_bwd`, `softmax_bwd`, `log_softmax_bwd`, `sdpa_bwd`, `embedding_bwd`,
`binary_broadcast`, `sum`/`mean`) on both CPU and CUDA via zero-copy DLPack (zero NumPy).
"""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute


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


def make_autograd_ops(torch: Any, helpers: Dict[str, Any]) -> Dict[str, Any]:
    """Builds all differentiable SynOP Rust `torch.autograd.Function` bridges."""
    _pt_to_synop = helpers["_pt_to_synop"]
    _synop_to_pt = helpers["_synop_to_pt"]
    _as_f32_if_needed = helpers["_as_f32_if_needed"]
    _cast_back = helpers["_cast_back"]
    _synop_scalar_tensor = helpers["_synop_scalar_tensor"]
    _pair = helpers["_pair"]
    _norm_dim = helpers["_norm_dim"]
    _synop_linear = helpers["_synop_linear"]
    _synop_matmul = helpers["_synop_matmul"]
    _synop_embedding = helpers["_synop_embedding"]
    _synop_layernorm = helpers["_synop_layernorm"]
    _synop_rmsnorm = helpers["_synop_rmsnorm"]
    _synop_softmax = helpers["_synop_softmax"]
    _synop_sdpa = helpers["_synop_sdpa"]
    _synop_repeat_kv = helpers["_synop_repeat_kv"]
    _synop_binary = helpers["_synop_binary"]
    _synop_unary = helpers["_synop_unary"]
    _synop_activation = helpers["_synop_activation"]
    _synop_reduce = helpers["_synop_reduce"]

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
            w_s = _pt_to_synop(w_saved, torch)[0].cast("float32") if ctx.has_w else SynopTensor.ones([d], device=str(x_s.device))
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
            w_s = _pt_to_synop(w_saved, torch)[0].cast("float32") if ctx.has_w else SynopTensor.ones([ctx.d], device=str(x_s.device))
            gx_s, gw_s = _compute.rmsnorm_bwd(go_s.cast("float32"), x_s.cast("float32"), w_s, ctx.eps)
            gx = _synop_to_pt(gx_s, torch, target_shape=x_sh, target_dtype=x_dt) if ctx.needs_input_grad[0] else None
            gw = _synop_to_pt(gw_s, torch, target_shape=w_saved.shape, target_dtype=w_saved.dtype) if (ctx.has_w and ctx.needs_input_grad[1]) else None
            return gx, gw, None, None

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
                bs_ = _synop_scalar_tensor(float(b_scalar), as_)
                ys = _synop_binary(as_, bs_, op)
                ctx.save_for_backward(a, torch.empty(0))
                ctx.a_sh, ctx.b_sh = a_sh, ()
                ctx.a_dt, ctx.b_dt = a_dt, a_dt
                return _synop_to_pt(ys, torch, target_shape=a_sh, target_dtype=a_dt)
            bs_, b_sh, b_dt = _pt_to_synop(b, torch)
            as_ = _synop_scalar_tensor(float(a_scalar), bs_)
            ys = _synop_binary(as_, bs_, op)
            ctx.save_for_backward(torch.empty(0), b)
            ctx.a_sh, ctx.b_sh = (), b_sh
            ctx.a_dt, ctx.b_dt = b_dt, b_dt
            return _synop_to_pt(ys, torch, target_shape=b_sh, target_dtype=b_dt)

        @staticmethod
        def backward(ctx, grad_out):
            a_sv, b_sv = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            go32 = go_s.cast("float32")
            op = ctx.op
            ga = gb = None

            if ctx.a_scalar is None and ctx.b_scalar is None:
                a_s = _pt_to_synop(a_sv, torch)[0].cast("float32")
                b_s = _pt_to_synop(b_sv, torch)[0].cast("float32")
                if ctx.needs_input_grad[0]:
                    if op == "add" or op == "sub":
                        ga_s = go32
                    elif op == "mul":
                        ga_s = _compute.binary_broadcast(go32, b_s, "mul")
                    else:  # div: da = dy / b
                        ga_s = _compute.binary_broadcast(go32, b_s, "div")
                    ga = _synop_to_pt(_unbroadcast_synop(ga_s, ctx.a_sh), torch, target_shape=ctx.a_sh, target_dtype=ctx.a_dt)
                if ctx.needs_input_grad[1]:
                    if op == "add":
                        gb_s = go32
                    elif op == "sub":
                        gb_s = _compute.unary_math(go32, "neg", 0.0, 0.0)
                    elif op == "mul":
                        gb_s = _compute.binary_broadcast(go32, a_s, "mul")
                    else:  # div: db = -dy * a / (b * b)
                        b2 = _compute.binary_broadcast(b_s, b_s, "mul")
                        gb_s = _compute.unary_math(_compute.binary_broadcast(_compute.binary_broadcast(go32, a_s, "mul"), b2, "div"), "neg", 0.0, 0.0)
                    gb = _synop_to_pt(_unbroadcast_synop(gb_s, ctx.b_sh), torch, target_shape=ctx.b_sh, target_dtype=ctx.b_dt)
                return ga, gb, None, None, None

            if ctx.b_scalar is not None:
                sc = _synop_scalar_tensor(float(ctx.b_scalar), go32)
                if ctx.needs_input_grad[0]:
                    if op in ("add", "sub"):
                        ga_s = go32
                    elif op == "mul":
                        ga_s = _compute.binary_broadcast(go32, sc, "mul")
                    else:
                        ga_s = _compute.binary_broadcast(go32, sc, "div")
                    ga = _synop_to_pt(ga_s, torch, target_shape=ctx.a_sh, target_dtype=ctx.a_dt)
                return ga, None, None, None, None

            # a_scalar is not None, b is tensor
            sc = _synop_scalar_tensor(float(ctx.a_scalar), go32)
            if ctx.needs_input_grad[1]:
                if op == "add":
                    gb_s = go32
                elif op == "sub":
                    gb_s = _compute.unary_math(go32, "neg", 0.0, 0.0)
                elif op == "mul":
                    gb_s = _compute.binary_broadcast(go32, sc, "mul")
                else:  # sc / b -> -dy * sc / (b * b)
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
            ctx.keepdim = bool(keepdim)
            t_sh = () if (dim is None and not keepdim) else None
            return _synop_to_pt(ys, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)

        @staticmethod
        def backward(ctx, grad_out):
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            go32 = go_s.cast("float32")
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
                inv = _synop_scalar_tensor(1.0 / float(count), gx_s)
                gx_s = _compute.binary_broadcast(gx_s, inv, "mul")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None, None

    class _SynopSoftmaxFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dim, log_mode, out_dt):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            ys = _synop_softmax(xs, dim, log_mode=log_mode)
            out = _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
            ctx.save_for_backward(out)
            ctx.dim = dim
            ctx.log_mode = bool(log_mode)
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            return out

        @staticmethod
        def backward(ctx, grad_out):
            (y,) = ctx.saved_tensors
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            y_s, _, _ = _pt_to_synop(y, torch)
            rank = len(ctx.x_sh)
            d = rank - 1 if ctx.dim is None else _norm_dim(int(ctx.dim), rank)
            go32 = go_s.cast("float32")
            y32 = y_s.cast("float32")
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
            ms = None
            m_bool = False
            if attn_mask is not None:
                m_bool = attn_mask.dtype == torch.bool
                ms = _pt_to_synop(attn_mask, torch)[0]
            # Fast native Flash GQA SDPA when no mask/non-default scale -> keep LSE for native `sdpa_bwd`!
            qd, kd = [int(x) for x in qs.shape], [int(x) for x in ks.shape]
            default_scale = 1.0 / math.sqrt(qd[3]) if len(qd) == 4 and qd[3] > 0 else 0.0
            is_default_scale = scale is None or abs(float(scale) - default_scale) <= 1e-6
            use_flash = (
                len(qd) == 4 and ms is None and is_default_scale and qd[3] <= 256 and qd[1] % kd[1] == 0
            )
            if use_flash:
                q32, _ = _as_f32_if_needed(qs, allow_half=False)
                k32 = ks.cast("float32")
                v32 = vs.cast("float32")
                out_s, lse_s = _compute.sdpa(q32, k32, v32, bool(is_causal))
                out_pt = _synop_to_pt(out_s, torch, target_shape=q_sh, target_dtype=q_dt)
                lse_pt = _synop_to_pt(lse_s, torch)
                ctx.save_for_backward(q, k, v, out_pt, lse_pt)
                ctx.use_flash = True
                ctx.is_causal = bool(is_causal)
                ctx.scale = scale
                ctx.has_mask = False
                return out_pt

            ys = _synop_sdpa(qs, ks, vs, ms, m_bool, 0.0, bool(is_causal), scale, torch)
            out_pt = _synop_to_pt(ys, torch, target_shape=q_sh, target_dtype=q_dt)
            ctx.save_for_backward(q, k, v, attn_mask if attn_mask is not None else torch.empty(0))
            ctx.use_flash = False
            ctx.is_causal = bool(is_causal)
            ctx.scale = scale
            ctx.has_mask = attn_mask is not None
            ctx.m_bool = m_bool
            return out_pt

        @staticmethod
        def backward(ctx, grad_out):
            go_s, _, _ = _pt_to_synop(grad_out, torch)
            go32 = go_s.cast("float32")
            if ctx.use_flash:
                q, k, v, out_pt, lse_pt = ctx.saved_tensors
                q_s, q_sh, q_dt = _pt_to_synop(q, torch)
                k_s, k_sh, k_dt = _pt_to_synop(k, torch)
                v_s, v_sh, v_dt = _pt_to_synop(v, torch)
                o_s = _pt_to_synop(out_pt, torch)[0].cast("float32")
                l_s = _pt_to_synop(lse_pt, torch)[0].cast("float32")
                dq_s, dk_s, dv_s = _compute.sdpa_bwd(
                    go32,
                    q_s.cast("float32"), k_s.cast("float32"), v_s.cast("float32"),
                    o_s, l_s, ctx.is_causal,
                )
                return (
                    _synop_to_pt(dq_s, torch, target_shape=q_sh, target_dtype=q_dt),
                    _synop_to_pt(dk_s, torch, target_shape=k_sh, target_dtype=k_dt),
                    _synop_to_pt(dv_s, torch, target_shape=v_sh, target_dtype=v_dt),
                    None, None, None,
                )

            # General SynOP Rust backward for masked / custom-scale GQA SDPA
            q, k, v, mask_sv = ctx.saved_tensors
            q_s, q_sh, q_dt = _pt_to_synop(q, torch)
            k_s, k_sh, k_dt = _pt_to_synop(k, torch)
            v_s, v_sh, v_dt = _pt_to_synop(v, torch)
            q32, k32, v32 = q_s.cast("float32"), k_s.cast("float32"), v_s.cast("float32")
            b, hq, sq, d = [int(x) for x in q_sh]
            hkv, sk = int(k_sh[1]), int(k_sh[2])
            rep = hq // hkv if hq != hkv else 1
            k_rep = _synop_repeat_kv(k32, rep)
            v_rep = _synop_repeat_kv(v32, rep)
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
                dv_s = dv_rep.reshape([b, hkv, rep, sk, d]).sum(2, False)
            else:
                dk_s, dv_s = dk_rep, dv_rep
            return (
                _synop_to_pt(dq_s, torch, target_shape=q_sh, target_dtype=q_dt),
                _synop_to_pt(dk_s, torch, target_shape=k_sh, target_dtype=k_dt),
                _synop_to_pt(dv_s, torch, target_shape=v_sh, target_dtype=v_dt),
                None, None, None,
            )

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
            return _synop_to_pt(ys, torch, target_shape=tuple(int(d) for d in indices.shape) + (int(weight.shape[1]),), target_dtype=w_dt)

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
            ys = _cast_back(_compute.conv1d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, int(stride), int(padding), int(dilation), int(groups)), x_orig)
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
            ys = _cast_back(_compute.conv2d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, st, pd, dl, int(groups)), x_orig)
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
            num_classes = int(l_sh[1])
            sentinel = num_classes
            tgt_mapped = torch.where(
                target == int(ignore_index),
                torch.full_like(target, sentinel),
                target,
            )
            ts = _pt_to_synop(tgt_mapped, torch)[0].cast("uint32")
            loss_val, dlogits_s = _compute.cross_entropy_ex_fwd_bwd(
                ls.cast("float32"), ts, sentinel, float(label_smoothing), str(reduction)
            )
            dlogits_pt = _synop_to_pt(dlogits_s, torch, target_shape=l_sh, target_dtype=l_dt)
            ctx.save_for_backward(dlogits_pt)
            ctx.l_sh = l_sh
            ctx.l_dt = l_dt
            out_s = _synop_scalar_tensor(float(loss_val), ls)
            return _synop_to_pt(out_s, torch, target_shape=(), target_dtype=l_dt)

        @staticmethod
        def backward(ctx, grad_out):
            (dlogits_pt,) = ctx.saved_tensors
            if not ctx.needs_input_grad[0]:
                return None, None, None, None, None
            dl_s = _pt_to_synop(dlogits_pt, torch)[0].cast("float32")
            go_s = _pt_to_synop(grad_out, torch)[0].cast("float32")
            gx_s = _compute.binary_broadcast(dl_s, go_s, "mul")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.l_sh, target_dtype=ctx.l_dt), None, None, None, None

    class _SynopNormFn(torch.autograd.Function):
        @staticmethod
        def forward(ctx, x, dim, keepdim, out_dt):
            xs, x_sh, x_dt = _pt_to_synop(x, torch)
            x32 = xs.cast("float32")
            sq = _compute.binary_broadcast(x32, x32, "mul")
            s = _synop_reduce(sq, "sum", dim, keepdim)
            y32 = _compute.unary_math(s, "sqrt", 0.0, 0.0)
            t_sh = () if (dim is None and not keepdim) else None
            y_pt = _synop_to_pt(y32, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
            ctx.save_for_backward(x, y_pt)
            ctx.x_sh = x_sh
            ctx.x_dt = x_dt
            ctx.dim = dim
            ctx.keepdim = bool(keepdim)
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
                norm_dims = sorted({_norm_dim(int(d), rank) for d in dims})
                bcast_sh = list(x_sh)
                for d in norm_dims:
                    bcast_sh[d] = 1
            go_b = go_s.reshape(bcast_sh)
            y_b = _compute.unary_math(y_s.reshape(bcast_sh), "clamp", 1e-12, 3.4028234e38)
            gx_s = _compute.binary_broadcast(_compute.binary_broadcast(go_b, x_s, "mul"), y_b, "div")
            return _synop_to_pt(gx_s, torch, target_shape=ctx.x_sh, target_dtype=ctx.x_dt), None, None, None

    return {
        "linear": _SynopLinearFn,
        "matmul": _SynopMatmulFn,
        "layernorm": _SynopLayerNormFn,
        "rmsnorm": _SynopRmsNormFn,
        "activation": _SynopActivationFn,
        "unary": _SynopUnaryFn,
        "binary": _SynopBinaryFn,
        "reduce": _SynopReduceFn,
        "softmax": _SynopSoftmaxFn,
        "sdpa": _SynopSdpaFn,
        "embedding": _SynopEmbeddingFn,
        "conv1d": _SynopConv1dFn,
        "conv2d": _SynopConv2dFn,
        "cross_entropy": _SynopCrossEntropyFn,
        "norm": _SynopNormFn,
    }


__all__ = ["make_autograd_ops"]
