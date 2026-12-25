"""Extended dispatch handlers: RNN/LSTM/GRU, ConvTranspose1d, GridSample, Min/Max, Rounding, Complex, Linalg, FFT."""

from __future__ import annotations

import math
from typing import Any, Dict, Tuple

from synop import _core
from synop._core import compute as _compute
from synop.hf.bridge import (
    _arg,
    _as_f32_if_needed,
    _cast_back,
    _is_floating_pt,
    _norm_dim,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
)
from synop.hf.ops_core import _synop_binary, _synop_matmul, _synop_reduce, _synop_unary
from synop.hf.ops_extended import (
    _synop_bernoulli,
    _synop_cdist,
    _synop_conv_transpose1d,
    _synop_cosh,
    _synop_cosine_similarity,
    _synop_erf,
    _synop_fft_nd,
    _synop_gru,
    _synop_irfft_1d,
    _synop_log_sigmoid,
    _synop_lstm,
    _synop_maximum,
    _synop_minimum,
    _synop_multinomial,
    _synop_polar,
    _synop_rfft_1d,
    _synop_rpow,
    _synop_sinh,
    _synop_tan,
    _synop_trunc,
    _synop_wkv_forward,
)


def handle_extended_op(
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
    """Dispatches extended PyTorch/HF/Diffusers/Audio/Vision/Linalg/FFT compute ops onto SynOP Rust."""

    # 1. Recurrent ops: torch.lstm / torch._VF.lstm / torch.gru / torch._VF.gru
    if func in tables.lstm_funcs and not grad_needed and len(args) >= 9 and isinstance(args[1], (list, tuple)):
        inp, hx, params, has_biases, num_layers, dropout_p, train_f, bidir, batch_first = args[:9]
        if _is_floating_pt(inp, torch) and (not train_f or float(dropout_p) == 0.0):
            mode.stats.record_synop("lstm")
            return mode._run_native(
                lambda: _synop_lstm(inp, hx, params, bool(has_biases), int(num_layers), bool(bidir), bool(batch_first), torch)
            )

    if func in tables.gru_funcs and not grad_needed and len(args) >= 9 and isinstance(args[1], torch.Tensor):
        inp, hx, params, has_biases, num_layers, dropout_p, train_f, bidir, batch_first = args[:9]
        if _is_floating_pt(inp, torch) and (not train_f or float(dropout_p) == 0.0):
            mode.stats.record_synop("gru")
            return mode._run_native(
                lambda: _synop_gru(inp, hx, params, bool(has_biases), int(num_layers), bool(bidir), bool(batch_first), torch)
            )

    # 2. ConvTranspose1d, GridSample, PixelShuffle/Unshuffle, CosineSimilarity, Bilinear
    if func is F.conv_transpose1d and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 1, "weight")
        b = _arg(args, kwargs, 2, "bias")
        stride = _arg(args, kwargs, 3, "stride", default=1)
        padding = _arg(args, kwargs, 4, "padding", default=0)
        output_padding = _arg(args, kwargs, 5, "output_padding", default=0)
        groups = _arg(args, kwargs, 6, "groups", default=1)
        dilation = _arg(args, kwargs, 7, "dilation", default=1)
        d_i = int(dilation[0]) if isinstance(dilation, (tuple, list)) else int(dilation)
        if _is_floating_pt(x, torch) and _is_floating_pt(w, torch) and d_i == 1:
            s_i = int(stride[0]) if isinstance(stride, (tuple, list)) else int(stride)
            p_i = int(padding[0]) if isinstance(padding, (tuple, list)) else int(padding)
            op_i = int(output_padding[0]) if isinstance(output_padding, (tuple, list)) else int(output_padding)
            mode.stats.record_synop("conv_transpose1d")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                ws, _, _ = _pt_to_synop(w, torch)
                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                return _synop_to_pt(_synop_conv_transpose1d(xs, ws, bs, s_i, p_i, op_i, int(groups)), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.grid_sample and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        grid = _arg(args, kwargs, 1, "grid")
        mode_g = str(_arg(args, kwargs, 2, "mode", default="bilinear"))
        pad_g = str(_arg(args, kwargs, 3, "padding_mode", default="zeros"))
        ac_g = bool(_arg(args, kwargs, 4, "align_corners", default=False) or False)
        if _is_floating_pt(x, torch) and _is_floating_pt(grid, torch) and x.ndim == 4 and mode_g in ("bilinear", "nearest"):
            mode.stats.record_synop("grid_sample")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                gs, _, _ = _pt_to_synop(grid, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                ys = _core.grid_sample(x32, gs.cast("float32"), mode_g, pad_g, ac_g)
                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in (F.pixel_shuffle, F.pixel_unshuffle):
        x = _arg(args, kwargs, 0, "input")
        r = int(_arg(args, kwargs, 1, "upscale_factor", "downscale_factor"))
        if _is_floating_pt(x, torch) and x.ndim >= 3:
            mode.stats.record_synop(fname)
            def _do():
                lead = tuple(int(d) for d in x.shape[:-3])
                c, h, w = [int(d) for d in x.shape[-3:]]
                if func is F.pixel_shuffle:
                    co = c // (r * r)
                    return x.reshape(*lead, co, r, r, h, w).permute(*range(len(lead)), len(lead), len(lead) + 3, len(lead) + 1, len(lead) + 4, len(lead) + 2).contiguous().reshape(*lead, co, h * r, w * r)
                return x.reshape(*lead, c, h // r, r, w // r, r).permute(*range(len(lead)), len(lead), len(lead) + 2, len(lead) + 4, len(lead) + 1, len(lead) + 3).contiguous().reshape(*lead, c * r * r, h // r, w // r)
            return mode._run_native(_do)

    if func is F.cosine_similarity and not grad_needed:
        x1 = _arg(args, kwargs, 0, "x1")
        x2 = _arg(args, kwargs, 1, "x2")
        dim_c = int(_arg(args, kwargs, 2, "dim", default=1))
        eps_c = float(_arg(args, kwargs, 3, "eps", default=1e-8))
        if _is_floating_pt(x1, torch) and _is_floating_pt(x2, torch):
            mode.stats.record_synop("cosine_similarity")
            def _do():
                s1, _, dt = _pt_to_synop(x1, torch)
                s2, _, _ = _pt_to_synop(x2, torch)
                return _synop_to_pt(_synop_cosine_similarity(s1, s2, dim_c, eps_c), torch, target_dtype=dt)
            return mode._run_native(_do)

    if func is torch.cdist and not grad_needed:
        x1 = _arg(args, kwargs, 0, "x1")
        x2 = _arg(args, kwargs, 1, "x2")
        p_cd = float(_arg(args, kwargs, 2, "p", default=2.0))
        if _is_floating_pt(x1, torch) and _is_floating_pt(x2, torch) and x1.ndim >= 2 and x2.ndim >= 2:
            mode.stats.record_synop("cdist")
            def _do():
                s1, _, dt = _pt_to_synop(x1, torch)
                s2, _, _ = _pt_to_synop(x2, torch)
                return _synop_to_pt(_synop_cdist(s1, s2, p_cd), torch, target_dtype=dt)
            return mode._run_native(_do)

    # 3. Elementwise Maximum / Minimum & Reduction Max / Min
    if func in tables.elem_minmax_funcs and kwargs.get("out") is None:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "other")
        is_max = func in tables.elem_max_funcs
        if _is_floating_pt(a, torch) and (isinstance(b, torch.Tensor) or isinstance(b, (int, float))):
            mode.stats.record_synop("maximum" if is_max else "minimum")
            if grad_needed:
                def _do_mm_ag():
                    b_t = b if isinstance(b, torch.Tensor) else torch.tensor(float(b), device=a.device, dtype=a.dtype)
                    diff = ag_ops["binary"].apply(a, b_t, "sub", None, None)
                    pos = ag_ops["activation"].apply(diff, "relu", 0.0)
                    return ag_ops["binary"].apply(b_t, pos, "add", None, None) if is_max else ag_ops["binary"].apply(a, pos, "sub", None, None)
                return mode._run_native(_do_mm_ag)
            def _do():
                as_, a_sh, a_dt = _pt_to_synop(a, torch)
                if isinstance(b, torch.Tensor):
                    out_dt = torch.promote_types(a.dtype, b.dtype)
                    bs_, b_sh, _ = _pt_to_synop(b.to(device=a.device, dtype=out_dt), torch)
                    ys = _synop_maximum(as_.cast("float32"), bs_.cast("float32")) if is_max else _synop_minimum(as_.cast("float32"), bs_.cast("float32"))
                    return _synop_to_pt(ys, torch, target_shape=() if (not a_sh and not b_sh) else None, target_dtype=out_dt)
                bs_ = _synop_scalar_tensor(float(b), as_)
                ys = _synop_maximum(as_, bs_) if is_max else _synop_minimum(as_, bs_)
                return _synop_to_pt(ys, torch, target_shape=a_sh, target_dtype=a_dt)
            return mode._run_native(_do)

    if func in (torch.max, torch.Tensor.max, torch.min, torch.Tensor.min) and not grad_needed and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        is_max = func in (torch.max, torch.Tensor.max)
        if _is_floating_pt(x, torch):
            # Case A: 2-tensor elementwise torch.max(a, b)
            if len(args) >= 2 and isinstance(args[1], torch.Tensor):
                b = args[1]
                mode.stats.record_synop("maximum" if is_max else "minimum")
                def _do_ew():
                    out_dt = torch.promote_types(x.dtype, b.dtype)
                    as_, a_sh, _ = _pt_to_synop(x.to(dtype=out_dt), torch)
                    bs_, b_sh, _ = _pt_to_synop(b.to(device=x.device, dtype=out_dt), torch)
                    ys = _synop_maximum(as_, bs_) if is_max else _synop_minimum(as_, bs_)
                    return _synop_to_pt(ys, torch, target_shape=() if (not a_sh and not b_sh) else None, target_dtype=out_dt)
                return mode._run_native(_do_ew)
            # Case B: global reduction torch.max(x)
            if len(args) == 1 and "dim" not in kwargs:
                mode.stats.record_synop("max" if is_max else "min")
                def _do_all():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    n = 1
                    for d in x32.shape:
                        n *= int(d)
                    vals, _ = _compute.max_min_dim(x32.reshape([n]), 0, is_max, False)
                    return _synop_to_pt(_cast_back(vals, x_orig), torch, target_shape=(), target_dtype=x_dt)
                return mode._run_native(_do_all)
            # Case C: dim reduction torch.max(x, dim, keepdim) -> namedtuple(values, indices)
            dim = _arg(args, kwargs, 1, "dim")
            keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
            if isinstance(dim, int):
                mode.stats.record_synop("max" if is_max else "min")
                def _do_dim():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    d = _norm_dim(int(dim), len(x32.shape))
                    vals, idxs = _compute.max_min_dim(x32, d, is_max, keepdim)
                    v_pt = _synop_to_pt(_cast_back(vals, x_orig), torch, target_dtype=x_dt)
                    i_pt = _synop_to_pt(idxs, torch, target_dtype=torch.int64)
                    ret_cls = torch.return_types.max if is_max else torch.return_types.min
                    return ret_cls((v_pt, i_pt))
                return mode._run_native(_do_dim)

    # 4. Rounding, Sign, Trunc, Frac (CPU & CUDA native Tensor methods!)
    if func in tables.rounding_map and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            rop, inplace = tables.rounding_map[func]
            mode.stats.record_synop(f"{rop}_" if inplace else rop)
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                if rop == "trunc":
                    ys = _synop_trunc(x32)
                elif rop == "frac":
                    ys = _compute.binary_broadcast(x32, _synop_trunc(x32), "sub")
                else:
                    ys = getattr(x32, rop)()
                res = _synop_to_pt(_cast_back(ys, x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
                if inplace:
                    x.copy_(res)
                    return x
                return res
            return mode._run_native(_do)

    # 5. Special Math: tan / sinh / cosh / erf / erfc / log2 / log10 / exp2 / logsigmoid
    if func in tables.special_unary_map and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            sop = tables.special_unary_map[func]
            mode.stats.record_synop(sop)
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                if sop == "tan":
                    ys = _synop_tan(xs)
                elif sop == "sinh":
                    ys = _synop_sinh(xs)
                elif sop == "cosh":
                    ys = _synop_cosh(xs)
                elif sop == "erf":
                    ys = _synop_erf(xs)
                elif sop == "erfc":
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    ys = _cast_back(_compute.binary_broadcast(_synop_scalar_tensor(1.0, x32), _synop_erf(x32), "sub"), x_orig)
                elif sop == "log2":
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    ys = _cast_back(_compute.binary_broadcast(_compute.unary_math(x32, "log", 0.0, 0.0), _synop_scalar_tensor(1.0 / math.log(2.0), x32), "mul"), x_orig)
                elif sop == "log10":
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    ys = _cast_back(_compute.binary_broadcast(_compute.unary_math(x32, "log", 0.0, 0.0), _synop_scalar_tensor(1.0 / math.log(10.0), x32), "mul"), x_orig)
                elif sop == "exp2":
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    ys = _cast_back(_compute.unary_math(_compute.binary_broadcast(x32, _synop_scalar_tensor(math.log(2.0), x32), "mul"), "exp", 0.0, 0.0), x_orig)
                else:
                    ys = _synop_log_sigmoid(xs)
                return _synop_to_pt(ys, torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    # 6. Complex Polar & Complex Arithmetic (Llama4 RoPE!) + Tensor Pow / __rpow__ + Rounding Div / Remainder
    if func is torch.polar and not grad_needed:
        abs_t = _arg(args, kwargs, 0, "abs")
        ang_t = _arg(args, kwargs, 1, "angle")
        if _is_floating_pt(abs_t, torch) and _is_floating_pt(ang_t, torch):
            mode.stats.record_synop("polar")
            return mode._run_native(lambda: _synop_polar(abs_t, ang_t, torch))

    if func in (torch.mul, torch.Tensor.mul, torch.Tensor.__mul__, torch.Tensor.__rmul__) and not grad_needed:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "other")
        if isinstance(a, torch.Tensor) and isinstance(b, torch.Tensor) and (a.is_complex() or b.is_complex()):
            mode.stats.record_synop("complex_mul")
            def _do():
                ar = _pt_to_synop(a.real if a.is_complex() else a, torch)[0].cast("float32")
                ai = _pt_to_synop(a.imag if a.is_complex() else torch.zeros_like(a), torch)[0].cast("float32")
                br = _pt_to_synop(b.real if b.is_complex() else b, torch)[0].cast("float32")
                bi = _pt_to_synop(b.imag if b.is_complex() else torch.zeros_like(b), torch)[0].cast("float32")
                rr = _compute.binary_broadcast(_compute.binary_broadcast(ar, br, "mul"), _compute.binary_broadcast(ai, bi, "mul"), "sub")
                ri = _compute.binary_broadcast(_compute.binary_broadcast(ar, bi, "mul"), _compute.binary_broadcast(ai, br, "mul"), "add")
                real_dt = a.real.dtype if a.is_complex() else b.real.dtype
                return torch.view_as_complex(torch.stack([_synop_to_pt(rr, torch, target_dtype=real_dt), _synop_to_pt(ri, torch, target_dtype=real_dt)], dim=-1).contiguous())
            return mode._run_native(_do)

    if func is torch.Tensor.__rpow__ and not grad_needed:
        exp_t = _arg(args, kwargs, 0, "input")
        base_v = _arg(args, kwargs, 1, "other")
        if _is_floating_pt(exp_t, torch) and isinstance(base_v, (int, float)) and float(base_v) > 0.0:
            mode.stats.record_synop("rpow")
            def _do():
                es, e_sh, e_dt = _pt_to_synop(exp_t, torch)
                return _synop_to_pt(_synop_rpow(float(base_v), es), torch, target_shape=e_sh, target_dtype=e_dt)
            return mode._run_native(_do)

    if func in tables.pow_funcs and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        exp_v = _arg(args, kwargs, 1, "exponent")
        if _is_floating_pt(x, torch) and isinstance(exp_v, torch.Tensor):
            if exp_v.numel() == 1:
                mode.stats.record_synop("pow")
                def _do_sc():
                    xs, x_sh, x_dt = _pt_to_synop(x, torch)
                    return _synop_to_pt(_synop_unary(xs, "pow", float(exp_v.item()), 0.0), torch, target_shape=x_sh, target_dtype=x_dt)
                return mode._run_native(_do_sc)
            mode.stats.record_synop("pow")
            def _do_tp():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                es, _, _ = _pt_to_synop(exp_v.to(device=x.device), torch)
                x32 = xs.cast("float32")
                ys = _compute.unary_math(_compute.binary_broadcast(es.cast("float32"), _compute.unary_math(x32, "log", 0.0, 0.0), "mul"), "exp", 0.0, 0.0)
                return _synop_to_pt(ys, torch, target_dtype=x_dt)
            return mode._run_native(_do_tp)
        if isinstance(x, (int, float)) and float(x) > 0.0 and _is_floating_pt(exp_v, torch):
            mode.stats.record_synop("rpow")
            def _do_rp():
                es, e_sh, e_dt = _pt_to_synop(exp_v, torch)
                return _synop_to_pt(_synop_rpow(float(x), es), torch, target_shape=e_sh, target_dtype=e_dt)
            return mode._run_native(_do_rp)

    if func in (torch.div, torch.Tensor.div, torch.floor_divide, torch.Tensor.__floordiv__) and not grad_needed and kwargs.get("out") is None:
        rmode = "floor" if func in (torch.floor_divide, torch.Tensor.__floordiv__) else kwargs.get("rounding_mode")
        if rmode in ("floor", "trunc"):
            a = _arg(args, kwargs, 0, "input")
            b = _arg(args, kwargs, 1, "other")
            if _is_floating_pt(a, torch) and (isinstance(b, torch.Tensor) or isinstance(b, (int, float))):
                mode.stats.record_synop(f"div_{rmode}")
                def _do():
                    as_, a_sh, a_dt = _pt_to_synop(a, torch)
                    bs_ = _pt_to_synop(b.to(device=a.device, dtype=a_dt), torch)[0] if isinstance(b, torch.Tensor) else _synop_scalar_tensor(float(b), as_)
                    q = _synop_binary(as_, bs_, "div").cast("float32")
                    ys = q.floor() if rmode == "floor" else _synop_trunc(q)
                    return _synop_to_pt(ys, torch, target_shape=a_sh if not isinstance(b, torch.Tensor) else None, target_dtype=a_dt)
                return mode._run_native(_do)

    if func in (torch.remainder, torch.Tensor.remainder, torch.Tensor.__mod__, torch.fmod, torch.Tensor.fmod) and not grad_needed:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "other")
        if _is_floating_pt(a, torch) and (isinstance(b, torch.Tensor) or isinstance(b, (int, float))):
            is_fmod = func in (torch.fmod, torch.Tensor.fmod)
            mode.stats.record_synop("fmod" if is_fmod else "remainder")
            def _do():
                as_, a_sh, a_dt = _pt_to_synop(a, torch)
                bs_ = _pt_to_synop(b.to(device=a.device, dtype=a_dt), torch)[0] if isinstance(b, torch.Tensor) else _synop_scalar_tensor(float(b), as_)
                a32, b32 = as_.cast("float32"), bs_.cast("float32")
                q = _compute.binary_broadcast(a32, b32, "div")
                qi = _synop_trunc(q) if is_fmod else q.floor()
                ys = _compute.binary_broadcast(a32, _compute.binary_broadcast(qi, b32, "mul"), "sub")
                return _synop_to_pt(ys, torch, target_shape=a_sh if not isinstance(b, torch.Tensor) else None, target_dtype=a_dt)
            return mode._run_native(_do)

    # 7. Fused FMA/Lerp/Outer/MV/Dot/Prod + Linalg + FFT
    if func in (torch.lerp, torch.Tensor.lerp) and not grad_needed:
        start = _arg(args, kwargs, 0, "input")
        end = _arg(args, kwargs, 1, "end")
        w = _arg(args, kwargs, 2, "weight")
        if _is_floating_pt(start, torch) and _is_floating_pt(end, torch):
            mode.stats.record_synop("lerp")
            def _do():
                ss, _, dt = _pt_to_synop(start, torch)
                es, _, _ = _pt_to_synop(end.to(device=start.device, dtype=dt), torch)
                ws = _pt_to_synop(w.to(device=start.device, dtype=dt), torch)[0] if isinstance(w, torch.Tensor) else _synop_scalar_tensor(float(w), ss)
                ys = _synop_binary(ss, _synop_binary(ws, _synop_binary(es, ss, "sub"), "mul"), "add")
                return _synop_to_pt(ys, torch, target_dtype=dt)
            return mode._run_native(_do)

    if func in (torch.addcmul, torch.Tensor.addcmul, torch.addcdiv, torch.Tensor.addcdiv) and not grad_needed:
        inp = _arg(args, kwargs, 0, "input")
        t1 = _arg(args, kwargs, 1, "tensor1")
        t2 = _arg(args, kwargs, 2, "tensor2")
        val = float(kwargs.get("value", 1.0))
        if _is_floating_pt(inp, torch) and _is_floating_pt(t1, torch) and _is_floating_pt(t2, torch):
            bop = "mul" if func in (torch.addcmul, torch.Tensor.addcmul) else "div"
            mode.stats.record_synop("addcmul" if bop == "mul" else "addcdiv")
            def _do():
                inps, _, dt = _pt_to_synop(inp, torch)
                s1, _, _ = _pt_to_synop(t1, torch)
                s2, _, _ = _pt_to_synop(t2, torch)
                term = _synop_binary(s1, s2, bop)
                if val != 1.0:
                    term = _synop_binary(term, _synop_scalar_tensor(val, term), "mul")
                return _synop_to_pt(_synop_binary(inps, term, "add"), torch, target_dtype=dt)
            return mode._run_native(_do)

    if func in (torch.outer, torch.mv, torch.dot, torch.Tensor.mv, torch.Tensor.dot) and not grad_needed:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "vec2", "vec", "tensor", "other")
        if _is_floating_pt(a, torch) and _is_floating_pt(b, torch):
            mode.stats.record_synop(fname)
            def _do():
                as_, a_sh, dt = _pt_to_synop(a, torch)
                bs_, b_sh, _ = _pt_to_synop(b, torch)
                if func is torch.outer:
                    ys = _synop_matmul(as_.reshape([int(a_sh[0]), 1]), bs_.reshape([1, int(b_sh[0])]))
                    return _synop_to_pt(ys, torch, target_shape=(int(a_sh[0]), int(b_sh[0])), target_dtype=dt)
                ys = _synop_matmul(as_, bs_)
                return _synop_to_pt(ys, torch, target_shape=() if func in (torch.dot, torch.Tensor.dot) else (int(a_sh[0]),), target_dtype=dt)
            return mode._run_native(_do)

    if func in (torch.prod, torch.Tensor.prod) and not grad_needed and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            dim = _arg(args, kwargs, 1, "dim")
            keepdim = bool(_arg(args, kwargs, 2, "keepdim", default=False))
            out_dt = kwargs.get("dtype", None)
            if dim is None or isinstance(dim, int):
                mode.stats.record_synop("prod")
                def _do():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                    d = None if dim is None else _norm_dim(int(dim), len(x32.shape))
                    ys = x32.prod(d, keepdim)
                    return _synop_to_pt(_cast_back(ys, x_orig), torch, target_shape=() if (d is None and not keepdim) else None, target_dtype=out_dt or x_dt)
                return mode._run_native(_do)

    # 8. Linear Algebra (`torch.linalg.*` -> SynOP `_core.tensor.*`)
    if func in tables.linalg_map and not grad_needed:
        a = _arg(args, kwargs, 0, "A", "input")
        if _is_floating_pt(a, torch) and a.ndim == 2:
            lop = tables.linalg_map[func]
            mode.stats.record_synop(f"linalg_{lop}")
            def _do():
                as_, _, dt = _pt_to_synop(a, torch)
                a32 = as_.cast("float32")
                if lop == "cholesky":
                    return _synop_to_pt(_core.tensor.cholesky(a32, bool(kwargs.get("upper", False))), torch, target_dtype=dt)
                if lop == "inv":
                    return _synop_to_pt(_core.tensor.inv(a32), torch, target_dtype=dt)
                if lop == "pinv":
                    return _synop_to_pt(_core.tensor.pinv(a32), torch, target_dtype=dt)
                if lop == "det":
                    return torch.tensor(float(_core.tensor.det(a32)), device=a.device, dtype=dt)
                if lop == "qr":
                    q, r = _core.tensor.qr(a32)
                    return torch.return_types.linalg_qr((_synop_to_pt(q, torch, target_dtype=dt), _synop_to_pt(r, torch, target_dtype=dt)))
                if lop == "eigh":
                    w, v = _core.tensor.eigh(a32)
                    return torch.return_types.linalg_eigh((_synop_to_pt(w, torch, target_dtype=dt), _synop_to_pt(v, torch, target_dtype=dt)))
                if lop == "solve":
                    b = _arg(args, kwargs, 1, "B")
                    bs = _pt_to_synop(b, torch)[0].cast("float32")
                    return _synop_to_pt(_core.tensor.solve(a32, bs), torch, target_dtype=dt)
                u, s, vt = _core.tensor.svd(a32)
                return torch.return_types.linalg_svd((_synop_to_pt(u, torch, target_dtype=dt), _synop_to_pt(s, torch, target_dtype=dt), _synop_to_pt(vt, torch, target_dtype=dt)))
            return mode._run_native(_do)

    # 9. Stochastic Sampling: Bernoulli & Multinomial (SpeechT5 / ViLT / LLM do_sample=True)
    if func in tables.bernoulli_funcs and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        if _is_floating_pt(x, torch):
            inplace = func is torch.Tensor.bernoulli_
            mode.stats.record_synop("bernoulli_" if inplace else "bernoulli")
            def _do_bern():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                p_arg = _arg(args, kwargs, 1, "p")
                if p_arg is not None and isinstance(p_arg, (int, float)):
                    probs = _synop_scalar_tensor(float(p_arg), xs).expand(list(xs.shape)).contiguous()
                elif p_arg is not None and isinstance(p_arg, torch.Tensor):
                    probs = _pt_to_synop(p_arg, torch)[0]
                else:
                    probs = xs
                res = _synop_to_pt(_synop_bernoulli(probs), torch, target_shape=x_sh, target_dtype=x_dt)
                if inplace:
                    x.copy_(res)
                    return x
                return res
            return mode._run_native(_do_bern)

    if func in tables.multinomial_funcs and not grad_needed and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input")
        num_samples = int(_arg(args, kwargs, 1, "num_samples"))
        replacement = bool(_arg(args, kwargs, 2, "replacement", default=False))
        if _is_floating_pt(x, torch) and x.ndim in (1, 2):
            mode.stats.record_synop("multinomial")
            return mode._run_native(lambda: _synop_multinomial(x, num_samples, replacement, torch))

    # 10. Fast Fourier Transforms (`torch.fft.*` -> SynOP `_core.fft.*`, CPU & CUDA cuFFT!)
    if func in tables.fft_map and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        fop = tables.fft_map[func]
        if isinstance(x, torch.Tensor) and (x.is_floating_point() or x.is_complex()):
            norm_f = kwargs.get("norm", None)
            if fop in ("fft", "ifft") and kwargs.get("n") is None:
                dim_f = int(_arg(args, kwargs, 2, "dim", default=-1))
                mode.stats.record_synop(f"fft_{fop}")
                return mode._run_native(lambda: _synop_fft_nd(x, [dim_f], fop == "ifft", norm_f, torch))
            if fop in ("fft2", "ifft2") and kwargs.get("s") is None:
                dims_f = _arg(args, kwargs, 2, "dim", default=(-2, -1))
                mode.stats.record_synop(f"fft_{fop}")
                return mode._run_native(lambda: _synop_fft_nd(x, list(dims_f), fop == "ifft2", norm_f, torch))
            if fop in ("fftn", "ifftn") and kwargs.get("s") is None:
                dims_f = _arg(args, kwargs, 2, "dim")
                dims_use = list(range(x.ndim)) if dims_f is None else list(dims_f)
                mode.stats.record_synop(f"fft_{fop}")
                return mode._run_native(lambda: _synop_fft_nd(x, dims_use, fop == "ifftn", norm_f, torch))
            if fop == "rfft" and kwargs.get("n") is None and x.is_floating_point():
                dim_f = int(_arg(args, kwargs, 2, "dim", default=-1))
                mode.stats.record_synop("fft_rfft")
                return mode._run_native(lambda: _synop_rfft_1d(x, dim_f, norm_f, torch))
            if fop == "irfft":
                n_f = _arg(args, kwargs, 1, "n")
                dim_f = int(_arg(args, kwargs, 2, "dim", default=-1))
                mode.stats.record_synop("fft_irfft")
                return mode._run_native(lambda: _synop_irfft_1d(x, int(n_f) if n_f is not None else None, dim_f, norm_f, torch))

    # 11. External HF Hub WKV Linear-Attention Kernel Interception -> Pure SynOP GPU Recurrence
    if fname in ("forward_with_state", "forward_with_state_bf16", "forward", "forward_bf16") and "_rwkv_cuda" in str(func):
        if len(args) in (5, 6) and all(isinstance(a, torch.Tensor) for a in args):
            mode.stats.record_synop("wkv_recurrence")
            st_arg = args[5] if len(args) == 6 else None
            mode._run_native(lambda: _synop_wkv_forward(args[0], args[1], args[2], args[3], args[4], st_arg, torch))
            return None

    return not_handled


__all__ = ["handle_extended_op"]
