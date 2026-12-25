"""Activation, math, reduction, scatter/histc, pad, interpolate, and pooling dispatch handlers."""

from __future__ import annotations

from typing import Any, Dict, Tuple

from synop import _core
from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.bridge import (
    _arg,
    _as_f32_if_needed,
    _cast_back,
    _is_floating_pt,
    _norm_dim,
    _pair,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
    _triple,
)
from synop.hf.ops_core import (
    _synop_activation,
    _synop_binary,
    _synop_glu,
    _synop_hardsigmoid,
    _synop_hardswish,
    _synop_mish,
    _synop_reduce,
    _synop_softplus,
    _synop_unary,
)
from synop.hf.ops_extended import _synop_dropout_mask


def handle_math_op(
    mode: Any,
    func: Any,
    fname: str,
    args: Tuple[Any, ...],
    kwargs: Dict[str, Any],
    grad_needed: bool,
    ag_ops: Dict[str, Any],
    tables: Any,
    torch: Any,
    F: Any,
    not_handled: Any,
) -> Any:
    """Dispatches activations, elemwise math, reductions, scatter/histc, pad, interpolate, and pooling."""

    # 7. Activations & Dropout
    if func in tables.act_map:
        x = _arg(args, kwargs, 0, "input")
        kind, alpha = tables.act_map[func]
        if _is_floating_pt(x, torch):
            mode.stats.record_synop(kind)
            if grad_needed:
                return mode._run_native(lambda: ag_ops["activation"].apply(x, kind, alpha))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_activation(xs, kind, alpha), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.gelu:
        x = _arg(args, kwargs, 0, "input")
        kind = "gelu" if str(_arg(args, kwargs, 1, "approximate", default="none")) == "tanh" else "gelu_exact"
        if _is_floating_pt(x, torch):
            mode.stats.record_synop(kind)
            if grad_needed:
                return mode._run_native(lambda: ag_ops["activation"].apply(x, kind, 0.0))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_activation(xs, kind, 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in (F.leaky_relu, F.elu, F.celu):
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            if func is F.leaky_relu:
                kind, alpha = "leaky_relu", float(_arg(args, kwargs, 1, "negative_slope", default=0.01))
            elif func is F.elu:
                kind, alpha = "elu", float(_arg(args, kwargs, 1, "alpha", default=1.0))
            else:
                kind, alpha = "celu", float(_arg(args, kwargs, 1, "alpha", default=1.0))
            mode.stats.record_synop(kind)
            if grad_needed:
                return mode._run_native(lambda: ag_ops["activation"].apply(x, kind, alpha))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_activation(xs, kind, alpha), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in (F.hardtanh, F.relu6):
        x = _arg(args, kwargs, 0, "input")
        lo = 0.0 if func is F.relu6 else float(_arg(args, kwargs, 1, "min_val", default=-1.0))
        hi = 6.0 if func is F.relu6 else float(_arg(args, kwargs, 2, "max_val", default=1.0))
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("relu6" if func is F.relu6 else "hardtanh")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["unary"].apply(x, "clamp", lo, hi))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.extra_act_funcs:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            if grad_needed:
                mode.stats.record_synop(fname)
                def _do_ag():
                    if func is F.softplus:
                        beta = float(_arg(args, kwargs, 1, "beta", default=1.0))
                        bx = ag_ops["binary"].apply(x, None, "mul", None, beta) if beta != 1.0 else x
                        pos = ag_ops["activation"].apply(bx, "relu", 0.0)
                        neg_abs = ag_ops["unary"].apply(ag_ops["unary"].apply(bx, "abs", 0.0, 0.0), "neg", 0.0, 0.0)
                        tail = ag_ops["unary"].apply(ag_ops["binary"].apply(ag_ops["unary"].apply(neg_abs, "exp", 0.0, 0.0), None, "add", None, 1.0), "log", 0.0, 0.0)
                        sp = ag_ops["binary"].apply(pos, tail, "add", None, None)
                        return ag_ops["binary"].apply(sp, None, "mul", None, 1.0 / beta) if beta != 1.0 else sp
                    if func is F.mish:
                        pos = ag_ops["activation"].apply(x, "relu", 0.0)
                        neg_abs = ag_ops["unary"].apply(ag_ops["unary"].apply(x, "abs", 0.0, 0.0), "neg", 0.0, 0.0)
                        sp = ag_ops["binary"].apply(pos, ag_ops["unary"].apply(ag_ops["binary"].apply(ag_ops["unary"].apply(neg_abs, "exp", 0.0, 0.0), None, "add", None, 1.0), "log", 0.0, 0.0), "add", None, None)
                        return ag_ops["binary"].apply(x, ag_ops["activation"].apply(sp, "tanh", 0.0), "mul", None, None)
                    if func is F.hardsigmoid:
                        return ag_ops["binary"].apply(ag_ops["unary"].apply(ag_ops["binary"].apply(x, None, "add", None, 3.0), "clamp", 0.0, 6.0), None, "mul", None, 1.0 / 6.0)
                    if func is F.hardswish:
                        gate = ag_ops["binary"].apply(ag_ops["unary"].apply(ag_ops["binary"].apply(x, None, "add", None, 3.0), "clamp", 0.0, 6.0), None, "mul", None, 1.0 / 6.0)
                        return ag_ops["binary"].apply(x, gate, "mul", None, None)
                    a_p, b_p = x.chunk(2, dim=int(_arg(args, kwargs, 1, "dim", default=-1)))
                    return ag_ops["binary"].apply(a_p, ag_ops["activation"].apply(b_p, "sigmoid", 0.0), "mul", None, None)
                return mode._run_native(_do_ag)
            mode.stats.record_synop(fname)
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                if func is F.mish:
                    ys = _synop_mish(xs)
                elif func is F.hardswish:
                    ys = _synop_hardswish(xs)
                elif func is F.hardsigmoid:
                    ys = _synop_hardsigmoid(xs)
                elif func is F.softplus:
                    ys = _synop_softplus(
                        xs,
                        beta=float(_arg(args, kwargs, 1, "beta", default=1.0)),
                        threshold=float(_arg(args, kwargs, 2, "threshold", default=20.0)),
                    )
                else:
                    return _synop_to_pt(_synop_glu(xs, dim=int(_arg(args, kwargs, 1, "dim", default=-1))), torch, target_dtype=x_dt)
                return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.dropout:
        x = _arg(args, kwargs, 0, "input")
        p = float(_arg(args, kwargs, 1, "p", default=0.5))
        training = bool(_arg(args, kwargs, 2, "training", default=True))
        if not training or p <= 0.0:
            mode.stats.record_synop("dropout_eval")
            return x
        if _is_floating_pt(x, torch) and p < 1.0:
            mode.stats.record_synop("dropout")
            if grad_needed:
                def _do_drp_ag():
                    dev_s = "cpu" if not x.is_cuda else f"cuda:{x.device.index or 0}"
                    mask_pt = _synop_to_pt(_synop_dropout_mask(x.shape, p, dev_s), torch, target_shape=x.shape, target_dtype=x.dtype)
                    return ag_ops["binary"].apply(x, mask_pt, "mul", None, None)
                return mode._run_native(_do_drp_ag)
            def _do_drp():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                mask = _synop_dropout_mask(x_sh, p, str(xs.device))
                return _synop_to_pt(_synop_binary(xs, mask, "mul"), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do_drp)

    # 8. Unary Math Ops
    if func in tables.unary_map:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            uop = tables.unary_map[func]
            mode.stats.record_synop(uop)
            if grad_needed:
                return mode._run_native(lambda: ag_ops["unary"].apply(x, uop, 0.0, 0.0))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_unary(xs, uop), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.pow_funcs:
        x = _arg(args, kwargs, 0, "input")
        exp_v = _arg(args, kwargs, 1, "exponent")
        if _is_floating_pt(x, torch) and isinstance(exp_v, (int, float)):
            mode.stats.record_synop("pow")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["unary"].apply(x, "pow", float(exp_v), 0.0))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_unary(xs, "pow", float(exp_v), 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.square_funcs:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("square")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["unary"].apply(x, "pow", 2.0, 0.0))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_unary(xs, "pow", 2.0, 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.clamp_funcs:
        x = _arg(args, kwargs, 0, "input")
        mn = _arg(args, kwargs, 1, "min")
        mx = _arg(args, kwargs, 2, "max")
        if _is_floating_pt(x, torch) and (mn is None or isinstance(mn, (int, float))) and (mx is None or isinstance(mx, (int, float))):
            lo = float(mn) if mn is not None else -3.4028234e38
            hi = float(mx) if mx is not None else 3.4028234e38
            mode.stats.record_synop("clamp")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["unary"].apply(x, "clamp", lo, hi))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.log1p_expm1_funcs and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            is_log1p = func in (torch.log1p, torch.Tensor.log1p)
            mode.stats.record_synop("log1p" if is_log1p else "expm1")
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                one = _synop_scalar_tensor(1.0, x32)
                if is_log1p:
                    ys = _compute.unary_math(_compute.binary_broadcast(one, x32, "add"), "log", 0.0, 0.0)
                else:
                    ys = _compute.binary_broadcast(_compute.unary_math(x32, "exp", 0.0, 0.0), one, "sub")
                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.inplace_unary_act_map:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            cat, op_k = tables.inplace_unary_act_map[func]
            mode.stats.record_synop(f"{op_k}_")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["inplace_unary_act"].apply(x, cat, op_k, 0.0, 0.0))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                ys = _synop_activation(xs, op_k, 0.0) if cat == "act" else _synop_unary(xs, op_k)
                x.copy_(_synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt))
                return x
            return mode._run_native(_do)

    if func is torch.Tensor.clamp_:
        x = _arg(args, kwargs, 0, "input")
        mn = _arg(args, kwargs, 1, "min")
        mx = _arg(args, kwargs, 2, "max")
        if _is_floating_pt(x, torch) and (mn is None or isinstance(mn, (int, float))) and (mx is None or isinstance(mx, (int, float))):
            lo = float(mn) if mn is not None else -3.4028234e38
            hi = float(mx) if mx is not None else 3.4028234e38
            mode.stats.record_synop("clamp_")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["inplace_unary_act"].apply(x, "unary", "clamp", lo, hi))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                x.copy_(_synop_to_pt(_synop_unary(xs, "clamp", lo, hi), torch, target_shape=x_sh, target_dtype=x_dt))
                return x
            return mode._run_native(_do)

    if func in tables.reciprocal_funcs:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("reciprocal")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["binary"].apply(None, x, "div", 1.0, None))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_binary(_synop_scalar_tensor(1.0, xs), xs, "div"), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in (torch.Tensor.__rsub__, torch.Tensor.__rtruediv__):
        self_t = _arg(args, kwargs, 0, "input")
        other = _arg(args, kwargs, 1, "other")
        if _is_floating_pt(self_t, torch) and isinstance(other, (int, float)):
            bop = "sub" if func is torch.Tensor.__rsub__ else "div"
            mode.stats.record_synop(bop)
            if grad_needed:
                return mode._run_native(lambda: ag_ops["binary"].apply(None, self_t, bop, float(other), None))
            def _do():
                ts, t_sh, t_dt = _pt_to_synop(self_t, torch)
                return _synop_to_pt(_synop_binary(_synop_scalar_tensor(float(other), ts), ts, bop), torch, target_shape=t_sh, target_dtype=t_dt)
            return mode._run_native(_do)

    # 9. Binary Arithmetic (out-of-place & in-place)
    if func in tables.binary_map and kwargs.get("alpha", 1) == 1 and kwargs.get("rounding_mode") is None and kwargs.get("out") is None:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "other")
        a_fl, b_fl = _is_floating_pt(a, torch), _is_floating_pt(b, torch)
        if (a_fl and (isinstance(b, torch.Tensor) or isinstance(b, (int, float)))) or (b_fl and (isinstance(a, torch.Tensor) or isinstance(a, (int, float)))):
            bop = tables.binary_map[func]
            mode.stats.record_synop(bop)
            if grad_needed:
                if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                    return mode._run_native(lambda: ag_ops["binary"].apply(a, b, bop, None, None))
                if a_fl:
                    return mode._run_native(lambda: ag_ops["binary"].apply(a, None, bop, None, float(b)))
                return mode._run_native(lambda: ag_ops["binary"].apply(None, b, bop, float(a), None))
            def _do():
                if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor):
                    out_dt = torch.promote_types(a.dtype, b.dtype)
                    dev = a.device if a_fl else b.device
                    a_d = a.to(device=dev, dtype=out_dt) if (a.device != dev or a.dtype != out_dt) else a
                    b_d = b.to(device=dev, dtype=out_dt) if (b.device != dev or b.dtype != out_dt) else b
                    as_, a_sh, _ = _pt_to_synop(a_d, torch)
                    bs_, b_sh, _ = _pt_to_synop(b_d, torch)
                    out_sh = () if (len(a_sh) == 0 and len(b_sh) == 0) else None
                    return _synop_to_pt(_synop_binary(as_, bs_, bop), torch, target_shape=out_sh, target_dtype=out_dt)
                if a_fl:
                    as_, a_sh, a_dt = _pt_to_synop(a, torch)
                    return _synop_to_pt(_synop_binary(as_, _synop_scalar_tensor(float(b), as_), bop), torch, target_shape=a_sh, target_dtype=a_dt)
                bs_, b_sh, b_dt = _pt_to_synop(b, torch)
                return _synop_to_pt(_synop_binary(_synop_scalar_tensor(float(a), bs_), bs_, bop), torch, target_shape=b_sh, target_dtype=b_dt)
            return mode._run_native(_do)

    if func in tables.inplace_binary_map and kwargs.get("alpha", 1) == 1 and kwargs.get("rounding_mode") is None:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "other")
        if _is_floating_pt(a, torch) and (isinstance(b, torch.Tensor) or isinstance(b, (int, float))):
            bop = tables.inplace_binary_map[func]
            mode.stats.record_synop(f"{bop}_")
            if grad_needed:
                if isinstance(b, torch.Tensor):
                    return mode._run_native(lambda: ag_ops["inplace_binary"].apply(a, b, bop, None))
                return mode._run_native(lambda: ag_ops["inplace_binary"].apply(a, None, bop, float(b)))
            def _do():
                as_, a_sh, a_dt = _pt_to_synop(a, torch)
                if isinstance(b, torch.Tensor):
                    b_d = b.to(device=a.device, dtype=a_dt) if (b.device != a.device or b.dtype != a_dt) else b
                    bs_ = _pt_to_synop(b_d, torch)[0]
                else:
                    bs_ = _synop_scalar_tensor(float(b), as_)
                a.copy_(_synop_to_pt(_synop_binary(as_, bs_, bop), torch, target_shape=a_sh, target_dtype=a_dt))
                return a
            return mode._run_native(_do)

    # 10. Reductions, Scatter/Index Accumulation, Histc
    if func in tables.reduce_funcs and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            out_dt = kwargs.get("dtype", None)
            if len(args) > 1 and isinstance(args[1], torch.dtype):
                dim, out_dt, keepdim = None, args[1], bool(kwargs.get("keepdim", False))
            else:
                dim = _arg(args, kwargs, 1, "dim")
                keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
            rkind = "mean" if func in (torch.mean, torch.Tensor.mean) else "sum"
            mode.stats.record_synop(rkind)
            if grad_needed:
                return mode._run_native(lambda: ag_ops["reduce"].apply(x, rkind, dim, keepdim, out_dt))
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                t_sh = () if (dim is None and not keepdim) else None
                return _synop_to_pt(_synop_reduce(xs, rkind, dim, keepdim), torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
            return mode._run_native(_do)

    if func in tables.var_std_funcs and not grad_needed and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            dim = _arg(args, kwargs, 1, "dim")
            if "correction" in kwargs and kwargs["correction"] is not None:
                corr = int(kwargs["correction"])
            elif "unbiased" in kwargs:
                corr = 1 if kwargs["unbiased"] else 0
            elif len(args) > 2 and isinstance(args[2], bool):
                corr = 1 if args[2] else 0
            else:
                corr = 1
            keepdim = bool(kwargs.get("keepdim", args[3] if len(args) > 3 else False))
            is_std = func in (torch.std, torch.Tensor.std)
            if isinstance(dim, int) and corr in (0, 1):
                mode.stats.record_synop("std" if is_std else "var")
                def _do():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    ys = _compute.var_dim(x32, _norm_dim(int(dim), len(x32.shape)), bool(corr == 1), keepdim)
                    if is_std:
                        ys = _compute.unary_math(ys, "sqrt", 0.0, 0.0)
                    return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                return mode._run_native(_do)

    if func in (torch.logsumexp, torch.Tensor.logsumexp) and not grad_needed and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        dim = _arg(args, kwargs, 1, "dim")
        keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
        if _is_floating_pt(x, torch) and isinstance(dim, int):
            mode.stats.record_synop("logsumexp")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                ys = _compute.logsumexp_dim(x32, _norm_dim(int(dim), len(x32.shape)), keepdim)
                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.amax_amin_funcs and not grad_needed and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        dim = _arg(args, kwargs, 1, "dim")
        keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
        if _is_floating_pt(x, torch) and isinstance(dim, int):
            is_max = func in (torch.amax, torch.Tensor.amax)
            mode.stats.record_synop("amax" if is_max else "amin")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                vals, _ = _compute.max_min_dim(x32, _norm_dim(int(dim), len(x32.shape)), is_max, keepdim)
                return _synop_to_pt(_cast_back(vals, x_orig), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.index_add_funcs:
        self_t = _arg(args, kwargs, 0, "input")
        dim = _arg(args, kwargs, 1, "dim")
        index = _arg(args, kwargs, 2, "index")
        source = _arg(args, kwargs, 3, "source")
        alpha = float(kwargs.get("alpha", 1.0))
        inplace = func is torch.Tensor.index_add_
        if _is_floating_pt(self_t, torch) and isinstance(index, torch.Tensor) and _is_floating_pt(source, torch):
            mode.stats.record_synop("index_add_" if inplace else "index_add")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["index_add"].apply(self_t, int(dim), index, source, alpha, inplace))
            def _do():
                if index.numel() == 0 or source.numel() == 0:
                    return self_t if inplace else self_t.clone()
                d = _norm_dim(int(dim), self_t.ndim)
                src_cast = source.to(device=self_t.device, dtype=self_t.dtype) if (source.device != self_t.device or source.dtype != self_t.dtype) else source
                idx_dev = index.to(device=self_t.device) if index.device != self_t.device else index
                src_sh = [int(v) for v in src_cast.shape]
                idx_view = [1] * len(src_sh)
                idx_view[d] = int(idx_dev.shape[0])
                idx_exp = idx_dev.reshape(idx_view).expand(src_sh).contiguous()
                xs, x_sh, x_dt = _pt_to_synop(self_t, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                src32 = _pt_to_synop(src_cast, torch)[0].cast("float32")
                if alpha != 1.0:
                    src32 = _compute.binary_broadcast(src32, _synop_scalar_tensor(alpha, src32), "mul")
                delta = _compute.scatter_add_dim([int(v) for v in x_sh], d, _pt_to_synop(idx_exp, torch)[0].cast("uint32"), src32)
                res = _synop_to_pt(_cast_back(_compute.binary_broadcast(x32, delta, "add"), x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
                if inplace:
                    self_t.copy_(res)
                    return self_t
                return res
            return mode._run_native(_do)

    if func in tables.scatter_add_funcs:
        self_t = _arg(args, kwargs, 0, "input")
        dim = _arg(args, kwargs, 1, "dim")
        index = _arg(args, kwargs, 2, "index")
        source = _arg(args, kwargs, 3, "src")
        inplace = func is torch.Tensor.scatter_add_
        if _is_floating_pt(self_t, torch) and isinstance(index, torch.Tensor) and _is_floating_pt(source, torch):
            mode.stats.record_synop("scatter_add_" if inplace else "scatter_add")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["scatter_add"].apply(self_t, int(dim), index, source, inplace))
            def _do():
                if index.numel() == 0 or source.numel() == 0:
                    return self_t if inplace else self_t.clone()
                d = _norm_dim(int(dim), self_t.ndim)
                src_cast = source.to(device=self_t.device, dtype=self_t.dtype) if (source.device != self_t.device or source.dtype != self_t.dtype) else source
                idx_dev = index.to(device=self_t.device) if index.device != self_t.device else index
                xs, x_sh, x_dt = _pt_to_synop(self_t, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                delta = _compute.scatter_add_dim([int(v) for v in x_sh], d, _pt_to_synop(idx_dev, torch)[0].cast("uint32"), _pt_to_synop(src_cast, torch)[0].cast("float32"))
                res = _synop_to_pt(_cast_back(_compute.binary_broadcast(x32, delta, "add"), x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
                if inplace:
                    self_t.copy_(res)
                    return self_t
                return res
            return mode._run_native(_do)

    if func in (torch.histc, torch.Tensor.histc) and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        bins = int(_arg(args, kwargs, 1, "bins", default=100))
        mn_v = float(_arg(args, kwargs, 2, "min", default=0.0))
        mx_v = float(_arg(args, kwargs, 3, "max", default=0.0))
        if isinstance(x, torch.Tensor) and bins > 0:
            mode.stats.record_synop("histc")
            def _do():
                flat = x.reshape(-1).float()
                if flat.numel() == 0:
                    return torch.zeros((bins,), device=x.device, dtype=x.dtype)
                lo, hi = (float(flat.min().item()), float(flat.max().item())) if mn_v == mx_v else (mn_v, mx_v)
                vals = flat[(flat >= lo) & (flat <= hi)]
                if vals.numel() == 0:
                    return torch.zeros((bins,), device=x.device, dtype=x.dtype)
                b_idx = torch.floor((vals - lo) / (hi - lo) * bins).clamp(0, bins - 1).to(torch.int32) if hi > lo else torch.zeros_like(vals, dtype=torch.int32)
                idx_s = _pt_to_synop(b_idx, torch)[0].cast("uint32")
                ones_s = SynopTensor.ones([int(vals.numel())], device=str(idx_s.device))
                return _synop_to_pt(_compute.scatter_add_dim([bins], 0, idx_s, ones_s), torch, target_shape=(bins,), target_dtype=x.dtype)
            return mode._run_native(_do)

    # 11. Spatial Pad (2D + General N-D + Negative-Crop + Differentiable Constant Pad) & Interpolate & Pooling (1D/2D/3D)
    if func is F.pad:
        x = _arg(args, kwargs, 0, "input")
        pad_spec = _arg(args, kwargs, 1, "pad")
        mode_p = _arg(args, kwargs, 2, "mode", default="constant")
        value = _arg(args, kwargs, 3, "value", default=0.0)
        if _is_floating_pt(x, torch) and pad_spec is not None and len(pad_spec) % 2 == 0 and (len(pad_spec) // 2) <= x.ndim:
            p_ints = [int(p) for p in pad_spec]
            if all(p == 0 for p in p_ints):
                mode.stats.record_synop("pad_noop")
                return x
            if grad_needed:
                if mode_p == "constant" and all(p >= 0 for p in p_ints):
                    mode.stats.record_synop("pad_nd")
                    return mode._run_native(lambda: ag_ops["pad"].apply(x, p_ints, float(0.0 if value is None else value)))
            elif any(p < 0 for p in p_ints):
                if mode_p == "constant" or all(p <= 0 for p in p_ints):
                    mode.stats.record_synop("pad_nd")
                    def _do_crop():
                        cur = x
                        pos_pads = list(p_ints)
                        for i in range(len(pos_pads) // 2):
                            pl, pr = pos_pads[2 * i], pos_pads[2 * i + 1]
                            axis = cur.ndim - 1 - i
                            sz = int(cur.shape[axis])
                            start, end = max(0, -pl), sz - max(0, -pr)
                            if start > 0 or end < sz:
                                cur = cur.narrow(axis, start, max(0, end - start))
                            pos_pads[2 * i], pos_pads[2 * i + 1] = max(0, pl), max(0, pr)
                        if all(p == 0 for p in pos_pads):
                            return cur.contiguous()
                        xs, _, x_dt = _pt_to_synop(cur, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        return _synop_to_pt(_cast_back(_core.pad(x32, pos_pads, float(0.0 if value is None else value)), x_orig), torch, target_dtype=x_dt)
                    return mode._run_native(_do_crop)
            elif mode_p == "constant":
                mode.stats.record_synop("pad_nd")
                def _do():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    return _synop_to_pt(_cast_back(_core.pad(x32, p_ints, float(0.0 if value is None else value)), x_orig), torch, target_dtype=x_dt)
                return mode._run_native(_do)
            elif x.ndim == 4 and len(p_ints) == 4 and mode_p in ("reflect", "replicate"):
                mode.stats.record_synop("pad_2d")
                mode_map = {"reflect": "reflection", "replicate": "replication"}
                def _do():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    return _synop_to_pt(_cast_back(_compute.pad_2d(x32, p_ints, mode_map[mode_p]), x_orig), torch, target_dtype=x_dt)
                return mode._run_native(_do)
            elif x.ndim == 3 and len(p_ints) == 2 and mode_p in ("reflect", "replicate"):
                mode.stats.record_synop("pad_1d")
                mode_map = {"reflect": "reflection", "replicate": "replication"}
                def _do():
                    xs, x_sh, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    x4 = x32.reshape([int(x_sh[0]), int(x_sh[1]), 1, int(x_sh[2])])
                    y4 = _compute.pad_2d(x4, [p_ints[0], p_ints[1], 0, 0], mode_map[mode_p])
                    y_sh = [int(d) for d in y4.shape]
                    return _synop_to_pt(_cast_back(y4.reshape([y_sh[0], y_sh[1], y_sh[3]]), x_orig), torch, target_dtype=x_dt)
                return mode._run_native(_do)

    if func is F.interpolate:
        x = _arg(args, kwargs, 0, "input")
        size = _arg(args, kwargs, 1, "size")
        scale_factor = _arg(args, kwargs, 2, "scale_factor")
        mode_i = str(_arg(args, kwargs, 3, "mode", default="nearest"))
        align_corners = _arg(args, kwargs, 4, "align_corners", default=False)
        if _is_floating_pt(x, torch) and (size is not None or scale_factor is not None):
            if x.ndim == 4 and mode_i in ("nearest", "bilinear", "bicubic", "area"):
                if size is not None:
                    out_hw = _pair(size)
                else:
                    sfs = (float(scale_factor[0]), float(scale_factor[1])) if isinstance(scale_factor, (tuple, list)) else (float(scale_factor), float(scale_factor))
                    out_hw = [int(int(x.shape[2]) * sfs[0]), int(int(x.shape[3]) * sfs[1])]
                if grad_needed and mode_i in ("nearest", "bilinear"):
                    mode.stats.record_synop("interpolate_2d")
                    return mode._run_native(lambda: ag_ops["interpolate2d"].apply(x, out_hw, mode_i, bool(align_corners or False)))
                if not grad_needed:
                    mode.stats.record_synop("interpolate_2d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        if mode_i == "area":
                            ys = _compute.adaptive_avg_pool2d(x32, out_hw)
                        else:
                            ys = _compute.interpolate_2d(x32, out_hw, mode_i, bool(align_corners or False))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return mode._run_native(_do)
            if not grad_needed and x.ndim == 3 and mode_i in ("nearest", "linear", "area"):
                if size is not None:
                    out_l = int(size[0]) if isinstance(size, (tuple, list)) else int(size)
                else:
                    sf = float(scale_factor[0]) if isinstance(scale_factor, (tuple, list)) else float(scale_factor)
                    out_l = int(int(x.shape[2]) * sf)
                mode.stats.record_synop("interpolate_1d")
                def _do1d():
                    xs, x_sh, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    x4 = x32.reshape([int(x_sh[0]), int(x_sh[1]), 1, int(x_sh[2])])
                    if mode_i == "area":
                        y4 = _compute.adaptive_avg_pool2d(x4, [1, out_l])
                    else:
                        m2 = "bilinear" if mode_i == "linear" else "nearest"
                        y4 = _compute.interpolate_2d(x4, [1, out_l], m2, bool(align_corners or False))
                    return _synop_to_pt(_cast_back(y4.reshape([int(x_sh[0]), int(x_sh[1]), out_l]), x_orig), torch, target_dtype=x_dt)
                return mode._run_native(_do1d)

    if func is F.adaptive_avg_pool1d and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        out_sz = _arg(args, kwargs, 1, "output_size")
        if _is_floating_pt(x, torch) and x.ndim in (2, 3) and out_sz is not None:
            out_l = int(out_sz[0]) if isinstance(out_sz, (tuple, list)) else int(out_sz)
            mode.stats.record_synop("adaptive_avg_pool1d")
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                if out_l == 1:
                    ys = _synop_reduce(x32, "mean", -1, True)
                elif len(x_sh) == 2:
                    ys = _compute.adaptive_avg_pool2d(x32.reshape([1, int(x_sh[0]), 1, int(x_sh[1])]), [1, out_l]).reshape([int(x_sh[0]), out_l])
                else:
                    ys = _compute.adaptive_avg_pool2d(x32.reshape([int(x_sh[0]), int(x_sh[1]), 1, int(x_sh[2])]), [1, out_l]).reshape([int(x_sh[0]), int(x_sh[1]), out_l])
                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in (F.max_pool1d, F.avg_pool1d) and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        ks = _arg(args, kwargs, 1, "kernel_size")
        st_p = _arg(args, kwargs, 2, "stride")
        pd_p = _arg(args, kwargs, 3, "padding", default=0)
        if _is_floating_pt(x, torch) and x.ndim == 3 and not kwargs.get("ceil_mode", False) and not kwargs.get("return_indices", False):
            k_i = int(ks[0]) if isinstance(ks, (tuple, list)) else int(ks)
            s_i = k_i if st_p is None else (int(st_p[0]) if isinstance(st_p, (tuple, list)) else int(st_p))
            p_i = int(pd_p[0]) if isinstance(pd_p, (tuple, list)) else int(pd_p)
            mode.stats.record_synop(fname)
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                x4 = x32.reshape([int(x_sh[0]), int(x_sh[1]), 1, int(x_sh[2])])
                y4 = _compute.max_pool2d(x4, [1, k_i], [1, s_i], [0, p_i])[0] if func is F.max_pool1d else _compute.avg_pool2d(x4, [1, k_i], [1, s_i], [0, p_i])
                y_sh = [int(d) for d in y4.shape]
                return _synop_to_pt(_cast_back(y4.reshape([y_sh[0], y_sh[1], y_sh[3]]), x_orig), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.adaptive_avg_pool3d and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        out_sz = _arg(args, kwargs, 1, "output_size")
        if _is_floating_pt(x, torch) and x.ndim == 5 and out_sz is not None and _triple(out_sz) == [1, 1, 1]:
            mode.stats.record_synop("adaptive_avg_pool3d")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_reduce(xs, "mean", (-3, -2, -1), True), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in (F.adaptive_avg_pool2d, F.max_pool2d, F.avg_pool2d):
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch) and x.ndim == 4:
            if grad_needed and not kwargs.get("return_indices", False) and not kwargs.get("ceil_mode", False):
                mode.stats.record_synop(fname)
                if func is F.adaptive_avg_pool2d:
                    out_sz = _pair(_arg(args, kwargs, 1, "output_size"))
                    return mode._run_native(lambda: ag_ops["pool2d"].apply(x, "adaptive_avg", None, None, None, out_sz))
                ks = _pair(_arg(args, kwargs, 1, "kernel_size"))
                st_raw = _arg(args, kwargs, 2, "stride")
                st_p = _pair(st_raw) if st_raw is not None else ks
                pd_p = _pair(_arg(args, kwargs, 3, "padding", default=0))
                pkind = "max" if func is F.max_pool2d else "avg"
                return mode._run_native(lambda: ag_ops["pool2d"].apply(x, pkind, ks, st_p, pd_p, None))
            if not grad_needed:
                from synop import functional_nn as _fnn
                mode.stats.record_synop(fname)
                def _do():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    if func is F.adaptive_avg_pool2d:
                        ys = _fnn.adaptive_avg_pool2d(xs, _arg(args, kwargs, 1, "output_size"))
                    elif func is F.max_pool2d:
                        ys = _fnn.max_pool2d(xs, _arg(args, kwargs, 1, "kernel_size"), stride=_arg(args, kwargs, 2, "stride"), padding=_arg(args, kwargs, 3, "padding", default=0))
                    else:
                        ys = _fnn.avg_pool2d(xs, _arg(args, kwargs, 1, "kernel_size"), stride=_arg(args, kwargs, 2, "stride"), padding=_arg(args, kwargs, 3, "padding", default=0))
                    return _synop_to_pt(ys, torch, target_dtype=x_dt)
                return mode._run_native(_do)

    return not_handled


__all__ = ["handle_math_op"]
