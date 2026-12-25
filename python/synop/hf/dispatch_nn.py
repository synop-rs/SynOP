"""NN/Linear/Conv/Norm/Attention/Loss dispatch handlers (`synop.hf.dispatch_nn`)."""

from __future__ import annotations

import math
from typing import Any, Dict, Optional, Tuple

from synop import _core
from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.bridge import (
    _arg,
    _as_f32_if_needed,
    _cast_back,
    _is_floating_pt,
    _pair,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
    _triple,
)
from synop.hf.ops_core import _synop_binary, _synop_embedding, _synop_linear, _synop_matmul
from synop.hf.ops_extended import _synop_conv_transpose2d_grouped
from synop.hf.ops_norm_attn import (
    _synop_batchnorm,
    _synop_groupnorm,
    _synop_instancenorm,
    _synop_layernorm,
    _synop_mha_forward,
    _synop_norm,
    _synop_rmsnorm,
    _synop_sdpa,
    _synop_softmax,
    _synop_weight_norm,
)


def handle_nn_op(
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
    """Dispatches linear/matmul/conv/norm/attention/softmax/loss ops onto SynOP Rust kernels."""

    # 1. Linear & AddMM
    if func is F.linear:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 1, "weight")
        b = _arg(args, kwargs, 2, "bias")
        if _is_floating_pt(x, torch) and _is_floating_pt(w, torch):
            mode.stats.record_synop("linear")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["linear"].apply(x, w, b))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                ws, _, _ = _pt_to_synop(w, torch)
                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                ys = _synop_linear(xs, ws, bs)
                return _synop_to_pt(ys, torch, target_shape=x_sh[:-1] + (int(w.shape[0]),), target_dtype=x_dt)
            return mode._run_native(_do)

    if func is torch.addmm or func is torch.Tensor.addmm:
        bias = _arg(args, kwargs, 0, "input")
        m1 = _arg(args, kwargs, 1, "mat1")
        m2 = _arg(args, kwargs, 2, "mat2")
        if (
            _is_floating_pt(bias, torch)
            and _is_floating_pt(m1, torch)
            and _is_floating_pt(m2, torch)
            and kwargs.get("beta", 1) == 1
            and kwargs.get("alpha", 1) == 1
        ):
            mode.stats.record_synop("addmm")
            if grad_needed:
                return mode._run_native(
                    lambda: ag_ops["binary"].apply(ag_ops["matmul"].apply(m1, m2), bias, "add", None, None)
                )
            def _do():
                m1s, _, dt = _pt_to_synop(m1, torch)
                m2s, _, _ = _pt_to_synop(m2, torch)
                bs, _, _ = _pt_to_synop(bias, torch)
                return _synop_to_pt(_synop_binary(_synop_matmul(m1s, m2s), bs, "add"), torch, target_dtype=dt)
            return mode._run_native(_do)

    # 2. Matmul / MM / BMM / BAddBMM / GroupedMM / Einsum
    if func in tables.matmul_funcs:
        a = _arg(args, kwargs, 0, "input")
        b = _arg(args, kwargs, 1, "other", "mat2")
        if _is_floating_pt(a, torch) and _is_floating_pt(b, torch):
            mode.stats.record_synop("matmul")
            if grad_needed and a.ndim >= 2 and b.ndim >= 2:
                return mode._run_native(lambda: ag_ops["matmul"].apply(a, b))
            if not grad_needed:
                def _do():
                    as_, a_sh, a_dt = _pt_to_synop(a, torch)
                    bs_, b_sh, _ = _pt_to_synop(b, torch)
                    out_sh = None if (len(a_sh) > 1 or len(b_sh) > 1) else ()
                    return _synop_to_pt(_synop_matmul(as_, bs_), torch, target_shape=out_sh, target_dtype=a_dt)
                return mode._run_native(_do)

    if (func is torch.baddbmm or func is torch.Tensor.baddbmm) and not grad_needed:
        inp = _arg(args, kwargs, 0, "input")
        b1 = _arg(args, kwargs, 1, "batch1")
        b2 = _arg(args, kwargs, 2, "batch2")
        beta = float(kwargs.get("beta", 1.0))
        alpha = float(kwargs.get("alpha", 1.0))
        if _is_floating_pt(inp, torch) and _is_floating_pt(b1, torch) and _is_floating_pt(b2, torch):
            mode.stats.record_synop("baddbmm")
            def _do():
                b1s, _, dt = _pt_to_synop(b1, torch)
                b2s, _, _ = _pt_to_synop(b2, torch)
                mm = _synop_matmul(b1s, b2s)
                if alpha != 1.0:
                    mm = _synop_binary(mm, _synop_scalar_tensor(alpha, mm), "mul")
                if beta == 0.0:
                    ys = mm
                else:
                    inps = _pt_to_synop(inp, torch)[0]
                    if beta != 1.0:
                        inps = _synop_binary(inps, _synop_scalar_tensor(beta, inps), "mul")
                    ys = _synop_binary(inps, mm, "add")
                return _synop_to_pt(ys, torch, target_dtype=dt)
            return mode._run_native(_do)

    if tables.grouped_mm_funcs and func in tables.grouped_mm_funcs:
        mat_a = _arg(args, kwargs, 0, "mat_a")
        mat_b = _arg(args, kwargs, 1, "mat_b")
        offs = kwargs.get("offs", args[2] if len(args) > 2 else None)
        bias_g = kwargs.get("bias", None)
        out_dt = kwargs.get("out_dtype", None)
        if _is_floating_pt(mat_a, torch) and _is_floating_pt(mat_b, torch):
            if mat_a.ndim == 2 and mat_b.ndim == 3 and offs is not None:
                mode.stats.record_synop("grouped_mm")
                if grad_needed:
                    return mode._run_native(lambda: ag_ops["grouped_mm"].apply(mat_a, mat_b, offs, bias_g, out_dt))
                def _do():
                    s_tot, n_out = int(mat_a.shape[0]), int(mat_b.shape[2])
                    tgt_dt = out_dt or mat_a.dtype
                    offs_list = [int(v) for v in offs.detach().cpu().tolist()]
                    chunks = []
                    prev = 0
                    for e, end in enumerate(offs_list):
                        if end > prev:
                            ye = _synop_matmul(_pt_to_synop(mat_a[prev:end], torch)[0], _pt_to_synop(mat_b[e], torch)[0])
                            if bias_g is not None:
                                ye = _synop_binary(ye, _pt_to_synop(bias_g[e], torch)[0], "add")
                            chunks.append(ye)
                        prev = end
                    if prev < s_tot:
                        dev_s = str(_pt_to_synop(mat_a[:1], torch)[0].device) if s_tot > 0 else "cpu"
                        z = SynopTensor.zeros([s_tot - prev, n_out], device=dev_s)
                        chunks.append(z.cast(str(chunks[0].dtype)) if chunks else z)
                    if not chunks:
                        ys = SynopTensor.zeros([s_tot, n_out], device=str(_pt_to_synop(mat_b[:1], torch)[0].device))
                    elif len(chunks) == 1:
                        ys = chunks[0]
                    else:
                        ys = _compute.cat_dim(chunks, 0)
                    return _synop_to_pt(ys, torch, target_shape=(s_tot, n_out), target_dtype=tgt_dt)
                return mode._run_native(_do)
            if mat_a.ndim == 3 and mat_b.ndim == 3 and offs is None:
                mode.stats.record_synop("grouped_mm")
                def _do():
                    as_, _, a_dt = _pt_to_synop(mat_a, torch)
                    bs_, _, _ = _pt_to_synop(mat_b, torch)
                    return _synop_to_pt(_synop_matmul(as_, bs_), torch, target_dtype=out_dt or a_dt)
                return mode._run_native(_do)

    if func is torch.einsum and not grad_needed and len(args) >= 2 and isinstance(args[0], str):
        eq = args[0]
        ops = list(args[1]) if (len(args) == 2 and isinstance(args[1], (list, tuple))) else list(args[1:])
        if ops and all(_is_floating_pt(t, torch) for t in ops):
            mode.stats.record_synop("einsum")
            def _do():
                ops_s = [_pt_to_synop(t, torch)[0].cast("float32") for t in ops]
                return _synop_to_pt(_core.tensor.einsum(eq, ops_s), torch, target_dtype=ops[0].dtype)
            return mode._run_native(_do)

    # 3. Embedding
    if func is F.embedding:
        idx = _arg(args, kwargs, 0, "input")
        weight = _arg(args, kwargs, 1, "weight")
        padding_idx = _arg(args, kwargs, 2, "padding_idx")
        if isinstance(idx, torch.Tensor) and _is_floating_pt(weight, torch) and kwargs.get("max_norm") is None:
            mode.stats.record_synop("embedding")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["embedding"].apply(idx, weight, padding_idx))
            def _do():
                is_, idx_sh, _ = _pt_to_synop(idx, torch)
                ws, _, w_dt = _pt_to_synop(weight, torch)
                ys = _synop_embedding(is_, ws, padding_idx)
                return _synop_to_pt(ys, torch, target_shape=idx_sh + (int(weight.shape[1]),), target_dtype=w_dt)
            return mode._run_native(_do)

    # 4. Convolutions (Conv1d / Conv2d / Conv3d / ConvTranspose2d)
    if func is F.conv1d:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 1, "weight")
        b = _arg(args, kwargs, 2, "bias")
        stride = _arg(args, kwargs, 3, "stride", default=1)
        padding = _arg(args, kwargs, 4, "padding", default=0)
        dilation = _arg(args, kwargs, 5, "dilation", default=1)
        groups = _arg(args, kwargs, 6, "groups", default=1)
        if _is_floating_pt(x, torch) and _is_floating_pt(w, torch):
            s_i = int(stride[0]) if isinstance(stride, (tuple, list)) else int(stride)
            d_i = int(dilation[0]) if isinstance(dilation, (tuple, list)) else int(dilation)
            asym_pad_1d: Optional[Tuple[int, int]] = None
            p_i: Optional[int] = None
            if isinstance(padding, str):
                p_str = padding.lower()
                if p_str == "valid":
                    p_i = 0
                elif p_str == "same" and s_i == 1:
                    tot_p = d_i * (int(w.shape[2]) - 1)
                    pl, pr = tot_p // 2, tot_p - (tot_p // 2)
                    if pl == pr:
                        p_i = pl
                    else:
                        asym_pad_1d, p_i = (pl, pr), 0
            else:
                p_i = int(padding[0]) if isinstance(padding, (tuple, list)) else int(padding)

            if p_i is not None:
                if grad_needed and asym_pad_1d is None:
                    mode.stats.record_synop("conv1d")
                    return mode._run_native(lambda: ag_ops["conv1d"].apply(x, w, b, s_i, p_i, d_i, int(groups)))
                if not grad_needed:
                    mode.stats.record_synop("conv1d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        if asym_pad_1d is not None:
                            x32 = _core.pad(x32, [asym_pad_1d[0], asym_pad_1d[1]], 0.0)
                        ys = _compute.conv1d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, s_i, p_i, d_i, int(groups))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return mode._run_native(_do)

    if func is F.conv2d:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 1, "weight")
        b = _arg(args, kwargs, 2, "bias")
        stride = _arg(args, kwargs, 3, "stride", default=1)
        padding = _arg(args, kwargs, 4, "padding", default=0)
        dilation = _arg(args, kwargs, 5, "dilation", default=1)
        groups = _arg(args, kwargs, 6, "groups", default=1)
        if _is_floating_pt(x, torch) and _is_floating_pt(w, torch):
            st_p, dl_p = _pair(stride), _pair(dilation)
            asym_pad_2d: Optional[list[int]] = None
            pd_p: Optional[list[int]] = None
            if isinstance(padding, str):
                p_str = padding.lower()
                if p_str == "valid":
                    pd_p = [0, 0]
                elif p_str == "same" and st_p == [1, 1]:
                    tph = dl_p[0] * (int(w.shape[2]) - 1)
                    tpw = dl_p[1] * (int(w.shape[3]) - 1)
                    pt, pb = tph // 2, tph - (tph // 2)
                    pl, pr = tpw // 2, tpw - (tpw // 2)
                    if pt == pb and pl == pr:
                        pd_p = [pt, pl]
                    else:
                        asym_pad_2d, pd_p = [pl, pr, pt, pb], [0, 0]
            else:
                pd_p = _pair(padding)

            if pd_p is not None:
                if grad_needed and asym_pad_2d is None:
                    mode.stats.record_synop("conv2d")
                    return mode._run_native(lambda: ag_ops["conv2d"].apply(x, w, b, st_p, pd_p, dl_p, int(groups)))
                if not grad_needed:
                    mode.stats.record_synop("conv2d")
                    def _do():
                        xs, _, x_dt = _pt_to_synop(x, torch)
                        ws, _, _ = _pt_to_synop(w, torch)
                        bs = _pt_to_synop(b, torch)[0] if b is not None else None
                        x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                        if asym_pad_2d is not None:
                            x32 = _core.pad(x32, asym_pad_2d, 0.0)
                        ys = _compute.conv2d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, st_p, pd_p, dl_p, int(groups))
                        return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
                    return mode._run_native(_do)

    if func is F.conv3d and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 1, "weight")
        b = _arg(args, kwargs, 2, "bias")
        stride = _arg(args, kwargs, 3, "stride", default=1)
        padding = _arg(args, kwargs, 4, "padding", default=0)
        dilation = _arg(args, kwargs, 5, "dilation", default=1)
        groups = _arg(args, kwargs, 6, "groups", default=1)
        if _is_floating_pt(x, torch) and _is_floating_pt(w, torch) and not isinstance(padding, str) and int(groups) == 1 and _triple(dilation) == [1, 1, 1]:
            mode.stats.record_synop("conv3d")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                ws, _, _ = _pt_to_synop(w, torch)
                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                ys = _core.conv3d(x32, ws.cast("float32"), bs.cast("float32") if bs is not None else None, tuple(_triple(stride)), tuple(_triple(padding)))
                return _synop_to_pt(_cast_back(ys, x_orig), torch, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.conv_transpose2d and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 1, "weight")
        b = _arg(args, kwargs, 2, "bias")
        stride = _arg(args, kwargs, 3, "stride", default=1)
        padding = _arg(args, kwargs, 4, "padding", default=0)
        output_padding = _arg(args, kwargs, 5, "output_padding", default=0)
        groups = _arg(args, kwargs, 6, "groups", default=1)
        dilation = _arg(args, kwargs, 7, "dilation", default=1)
        if _is_floating_pt(x, torch) and _is_floating_pt(w, torch) and _pair(dilation) == [1, 1]:
            mode.stats.record_synop("conv_transpose2d")
            def _do():
                xs, _, x_dt = _pt_to_synop(x, torch)
                ws, _, _ = _pt_to_synop(w, torch)
                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                ys = _synop_conv_transpose2d_grouped(xs, ws, bs, _pair(stride), _pair(padding), _pair(output_padding), int(groups))
                return _synop_to_pt(ys, torch, target_dtype=x_dt)
            return mode._run_native(_do)

    # 5. Normalizations (LayerNorm / RMSNorm / GroupNorm / BatchNorm / InstanceNorm / WeightNorm / Normalize / Lp Norm)
    if func is F.layer_norm:
        x = _arg(args, kwargs, 0, "input")
        ns = _arg(args, kwargs, 1, "normalized_shape")
        w = _arg(args, kwargs, 2, "weight")
        b = _arg(args, kwargs, 3, "bias")
        eps = _arg(args, kwargs, 4, "eps", default=1e-5)
        ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(v) for v in ns)
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("layernorm")
            if grad_needed and len(ns_t) == 1:
                return mode._run_native(lambda: ag_ops["layernorm"].apply(x, w, b, ns_t, float(eps)))
            if not grad_needed:
                def _do():
                    xs, x_sh, x_dt = _pt_to_synop(x, torch)
                    ws = _pt_to_synop(w, torch)[0] if w is not None else None
                    bs = _pt_to_synop(b, torch)[0] if b is not None else None
                    return _synop_to_pt(_synop_layernorm(xs, ns_t, ws, bs, float(eps)), torch, target_shape=x_sh, target_dtype=x_dt)
                return mode._run_native(_do)

    if tables.rms_norm_fn is not None and func is tables.rms_norm_fn:
        x = _arg(args, kwargs, 0, "input")
        ns = _arg(args, kwargs, 1, "normalized_shape")
        w = _arg(args, kwargs, 2, "weight")
        eps = _arg(args, kwargs, 3, "eps")
        ns_t = (int(ns),) if isinstance(ns, int) else tuple(int(v) for v in ns)
        if _is_floating_pt(x, torch) and len(ns_t) == 1:
            mode.stats.record_synop("rmsnorm")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["rmsnorm"].apply(x, w, ns_t, eps))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                ws = _pt_to_synop(w, torch)[0] if w is not None else None
                return _synop_to_pt(_synop_rmsnorm(xs, ns_t, ws, eps), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.group_norm:
        x = _arg(args, kwargs, 0, "input")
        ng = _arg(args, kwargs, 1, "num_groups")
        w = _arg(args, kwargs, 2, "weight")
        b = _arg(args, kwargs, 3, "bias")
        eps = _arg(args, kwargs, 4, "eps", default=1e-5)
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("groupnorm")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["groupnorm"].apply(x, int(ng), w, b, float(eps)))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                ws = _pt_to_synop(w, torch)[0] if w is not None else None
                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                return _synop_to_pt(_synop_groupnorm(xs, int(ng), ws, bs, float(eps)), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func is F.batch_norm:
        x = _arg(args, kwargs, 0, "input")
        rm = _arg(args, kwargs, 1, "running_mean")
        rv = _arg(args, kwargs, 2, "running_var")
        w = _arg(args, kwargs, 3, "weight")
        b = _arg(args, kwargs, 4, "bias")
        training = _arg(args, kwargs, 5, "training", default=False)
        momentum = _arg(args, kwargs, 6, "momentum", default=0.1)
        eps = _arg(args, kwargs, 7, "eps", default=1e-5)
        if _is_floating_pt(x, torch):
            if grad_needed and x.ndim == 4 and bool(training):
                mode.stats.record_synop("batchnorm")
                return mode._run_native(lambda: ag_ops["batchnorm2d"].apply(x, rm, rv, w, b, True, float(momentum or 0.1), float(eps)))
            if not grad_needed:
                mode.stats.record_synop("batchnorm")
                def _do():
                    xs, x_sh, x_dt = _pt_to_synop(x, torch)
                    rms = _pt_to_synop(rm, torch)[0] if rm is not None else None
                    rvs = _pt_to_synop(rv, torch)[0] if rv is not None else None
                    ws = _pt_to_synop(w, torch)[0] if w is not None else None
                    bs = _pt_to_synop(b, torch)[0] if b is not None else None
                    return _synop_to_pt(_synop_batchnorm(xs, rms, rvs, ws, bs, bool(training), float(momentum or 0.1), float(eps)), torch, target_shape=x_sh, target_dtype=x_dt)
                return mode._run_native(_do)

    if func is F.instance_norm and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        w = _arg(args, kwargs, 3, "weight")
        b = _arg(args, kwargs, 4, "bias")
        eps = _arg(args, kwargs, 7, "eps", default=1e-5)
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("instancenorm")
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                ws = _pt_to_synop(w, torch)[0] if w is not None else None
                bs = _pt_to_synop(b, torch)[0] if b is not None else None
                return _synop_to_pt(_synop_instancenorm(xs, ws, bs, float(eps)), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if tables.weight_norm_fn is not None and func is tables.weight_norm_fn and not grad_needed:
        v = _arg(args, kwargs, 0, "v")
        g = _arg(args, kwargs, 1, "g")
        dim_w = _arg(args, kwargs, 2, "dim", default=0)
        if _is_floating_pt(v, torch) and _is_floating_pt(g, torch):
            mode.stats.record_synop("weight_norm")
            def _do():
                vs, v_sh, v_dt = _pt_to_synop(v, torch)
                gs, _, _ = _pt_to_synop(g, torch)
                return _synop_to_pt(_synop_weight_norm(vs, gs, int(dim_w)), torch, target_shape=v_sh, target_dtype=v_dt)
            return mode._run_native(_do)

    if func is F.normalize and not grad_needed:
        x = _arg(args, kwargs, 0, "input")
        p = _arg(args, kwargs, 1, "p", default=2.0)
        dim_n = int(_arg(args, kwargs, 2, "dim", default=1))
        eps_n = float(_arg(args, kwargs, 3, "eps", default=1e-12))
        if _is_floating_pt(x, torch) and (p in (1, 1.0, 2, 2.0) or (isinstance(p, (int, float)) and p > 0 and math.isfinite(float(p)))):
            mode.stats.record_synop("normalize")
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                x32, x_orig = _as_f32_if_needed(xs, allow_half=False)
                denom = _compute.unary_math(_synop_norm(x32, p, dim_n, True), "clamp", eps_n, 3.4028234e38)
                return _synop_to_pt(_cast_back(_compute.binary_broadcast(x32, denom, "div"), x_orig), torch, target_shape=x_sh, target_dtype=x_dt)
            return mode._run_native(_do)

    if func in tables.norm_funcs and kwargs.get("out") is None:
        x = _arg(args, kwargs, 0, "input", "A")
        ord_val = _arg(args, kwargs, 1, "p", "ord", default=2)
        dim_n = _arg(args, kwargs, 2, "dim")
        keepdim_n = bool(_arg(args, kwargs, 3, "keepdim", default=False))
        out_dt = kwargs.get("dtype", None)
        if _is_floating_pt(x, torch):
            if grad_needed and ord_val in (2, 2.0, None, "fro"):
                mode.stats.record_synop("norm")
                return mode._run_native(lambda: ag_ops["norm"].apply(x, dim_n, keepdim_n, out_dt))
            if not grad_needed and (ord_val in (None, "fro", 1, 1.0, 2, 2.0) or (isinstance(ord_val, (int, float)) and ord_val > 0 and math.isfinite(float(ord_val)))):
                mode.stats.record_synop("norm")
                def _do():
                    xs, _, x_dt = _pt_to_synop(x, torch)
                    ys = _synop_norm(xs, ord_val, dim_n, keepdim_n)
                    t_sh = () if (dim_n is None and not keepdim_n) else None
                    return _synop_to_pt(ys, torch, target_shape=t_sh, target_dtype=out_dt or x_dt)
                return mode._run_native(_do)

    # 6. SDPA, MultiheadAttention, Softmax, LogSoftmax, Losses
    if func is F.scaled_dot_product_attention:
        q = _arg(args, kwargs, 0, "query")
        k = _arg(args, kwargs, 1, "key")
        v = _arg(args, kwargs, 2, "value")
        attn_mask = _arg(args, kwargs, 3, "attn_mask")
        dropout_p = _arg(args, kwargs, 4, "dropout_p", default=0.0)
        is_causal = _arg(args, kwargs, 5, "is_causal", default=False)
        scale = kwargs.get("scale", None)
        if _is_floating_pt(q, torch) and _is_floating_pt(k, torch) and _is_floating_pt(v, torch) and float(dropout_p) == 0.0:
            mode.stats.record_synop("sdpa")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["sdpa"].apply(q, k, v, attn_mask, bool(is_causal), scale))
            def _do():
                qs, q_sh, q_dt = _pt_to_synop(q, torch)
                ks, _, _ = _pt_to_synop(k, torch)
                vs, v_sh, _ = _pt_to_synop(v, torch)
                ms = _pt_to_synop(attn_mask, torch)[0] if attn_mask is not None else None
                m_bool = attn_mask.dtype == torch.bool if attn_mask is not None else False
                out_sh = q_sh[:-1] + (v_sh[-1],)
                return _synop_to_pt(_synop_sdpa(qs, ks, vs, ms, m_bool, float(dropout_p), bool(is_causal), scale, torch), torch, target_shape=out_sh, target_dtype=q_dt)
            return mode._run_native(_do)

    if func is F.multi_head_attention_forward and not grad_needed:
        q = _arg(args, kwargs, 0, "query")
        k = _arg(args, kwargs, 1, "key")
        v = _arg(args, kwargs, 2, "value")
        num_heads = _arg(args, kwargs, 4, "num_heads")
        in_proj_weight = _arg(args, kwargs, 5, "in_proj_weight")
        in_proj_bias = _arg(args, kwargs, 6, "in_proj_bias")
        bias_k = _arg(args, kwargs, 7, "bias_k")
        bias_v = _arg(args, kwargs, 8, "bias_v")
        add_zero_attn = bool(_arg(args, kwargs, 9, "add_zero_attn", default=False))
        dropout_p = float(_arg(args, kwargs, 10, "dropout_p", default=0.0))
        out_proj_weight = _arg(args, kwargs, 11, "out_proj_weight")
        out_proj_bias = _arg(args, kwargs, 12, "out_proj_bias")
        training = bool(_arg(args, kwargs, 13, "training", default=True))
        key_padding_mask = _arg(args, kwargs, 14, "key_padding_mask")
        need_weights = bool(_arg(args, kwargs, 15, "need_weights", default=True))
        attn_mask = _arg(args, kwargs, 16, "attn_mask")
        use_sep = bool(_arg(args, kwargs, 17, "use_separate_proj_weight", default=False))
        q_pw = _arg(args, kwargs, 18, "q_proj_weight")
        k_pw = _arg(args, kwargs, 19, "k_proj_weight")
        v_pw = _arg(args, kwargs, 20, "v_proj_weight")
        static_k = _arg(args, kwargs, 21, "static_k")
        static_v = _arg(args, kwargs, 22, "static_v")
        avg_w = bool(_arg(args, kwargs, 23, "average_attn_weights", default=True))
        is_causal = bool(_arg(args, kwargs, 24, "is_causal", default=False))
        if (
            _is_floating_pt(q, torch) and _is_floating_pt(k, torch) and _is_floating_pt(v, torch)
            and bias_k is None and bias_v is None and not add_zero_attn
            and static_k is None and static_v is None and (not training or dropout_p == 0.0)
        ):
            mode.stats.record_synop("multi_head_attention_forward")
            return mode._run_native(
                lambda: _synop_mha_forward(
                    q, k, v, int(num_heads), in_proj_weight, in_proj_bias,
                    out_proj_weight, out_proj_bias, key_padding_mask, need_weights,
                    attn_mask, use_sep, q_pw, k_pw, v_pw, avg_w, is_causal, torch,
                )
            )

    if func in tables.softmax_funcs:
        x = _arg(args, kwargs, 0, "input")
        dim = _arg(args, kwargs, 1, "dim")
        out_dt = kwargs.get("dtype", None)
        log_mode = func in tables.log_softmax_funcs
        if _is_floating_pt(x, torch):
            mode.stats.record_synop("log_softmax" if log_mode else "softmax")
            if grad_needed:
                return mode._run_native(lambda: ag_ops["softmax"].apply(x, dim, log_mode, out_dt))
            def _do():
                xs, x_sh, x_dt = _pt_to_synop(x, torch)
                return _synop_to_pt(_synop_softmax(xs, dim, log_mode=log_mode), torch, target_shape=x_sh, target_dtype=out_dt or x_dt)
            return mode._run_native(_do)

    if func is F.cross_entropy:
        logits = _arg(args, kwargs, 0, "input")
        target = _arg(args, kwargs, 1, "target")
        weight = _arg(args, kwargs, 2, "weight")
        ignore_index = _arg(args, kwargs, 4, "ignore_index", default=-100)
        reduction = _arg(args, kwargs, 6, "reduction", default="mean")
        label_smoothing = _arg(args, kwargs, 7, "label_smoothing", default=0.0)
        if (
            _is_floating_pt(logits, torch) and isinstance(target, torch.Tensor)
            and not target.is_floating_point() and logits.ndim == 2 and target.ndim == 1
            and weight is None and reduction in ("mean", "sum")
        ):
            mode.stats.record_synop("cross_entropy")
            if grad_needed:
                return mode._run_native(
                    lambda: ag_ops["cross_entropy"].apply(logits, target, int(ignore_index), float(label_smoothing), str(reduction))
                )
            def _do():
                ls, l_sh, l_dt = _pt_to_synop(logits, torch)
                sentinel = int(l_sh[1])
                tgt_mapped = torch.where(target == int(ignore_index), torch.full_like(target, sentinel), target)
                ts = _pt_to_synop(tgt_mapped, torch)[0].cast("uint32")
                loss_val, _ = _compute.cross_entropy_ex_fwd_bwd(ls.cast("float32"), ts, sentinel, float(label_smoothing), str(reduction))
                return _synop_to_pt(_synop_scalar_tensor(float(loss_val), ls), torch, target_shape=(), target_dtype=l_dt)
            return mode._run_native(_do)

    if func in tables.scalar_loss_funcs:
        pred = _arg(args, kwargs, 0, "input")
        target = _arg(args, kwargs, 1, "target")
        reduction = str(kwargs.get("reduction", "mean"))
        if _is_floating_pt(pred, torch) and _is_floating_pt(target, torch) and reduction in ("mean", "sum"):
            if func is not F.binary_cross_entropy_with_logits or (kwargs.get("weight") is None and kwargs.get("pos_weight") is None):
                kind = (
                    "mse" if func is F.mse_loss
                    else ("l1" if func is F.l1_loss else ("smooth_l1" if func is F.smooth_l1_loss else "bce"))
                )
                beta = float(kwargs.get("beta", 1.0))
                mode.stats.record_synop(fname)
                if grad_needed:
                    return mode._run_native(lambda: ag_ops["scalar_loss"].apply(pred, target, kind, beta, reduction))
                def _do():
                    ps, _, p_dt = _pt_to_synop(pred, torch)
                    ts, _, _ = _pt_to_synop(target, torch)
                    p32, t32 = ps.cast("float32"), ts.cast("float32")
                    n_el = float(pred.numel()) if pred.numel() > 0 else 1.0
                    if kind == "smooth_l1":
                        val, _ = _compute.smooth_l1_loss_fwd_bwd(p32, t32, beta, reduction)
                    else:
                        if kind == "mse":
                            val, _ = _compute.mse_loss_fwd_bwd(p32, t32)
                        elif kind == "l1":
                            val, _ = _compute.l1_loss_fwd_bwd(p32, t32)
                        else:
                            val, _ = _compute.bce_with_logits_fwd_bwd(p32, t32)
                        if reduction == "sum":
                            val = float(val) * n_el
                    return _synop_to_pt(_synop_scalar_tensor(float(val), ps), torch, target_shape=(), target_dtype=p_dt)
                return mode._run_native(_do)

    return not_handled


__all__ = ["handle_nn_op"]
