"""Extended pure-SynOP operators: RNN/LSTM/GRU, ConvTranspose1d/2d, complex/trig/rounding/distance."""

from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

from synop import _core
from synop._core import Tensor as SynopTensor
from synop._core import compute as _compute
from synop.hf.bridge import (
    _as_f32_if_needed,
    _cast_back,
    _norm_dim,
    _pair,
    _pt_to_synop,
    _synop_scalar_tensor,
    _synop_to_pt,
)
from synop.hf.ops_core import (
    _synop_activation,
    _synop_binary,
    _synop_linear,
    _synop_matmul,
    _synop_reduce,
    _synop_softplus,
    _synop_unary,
)
from synop.hf.ops_norm_attn import _synop_norm


# ---------------------------------------------------------------------------
# Elementwise Min / Max / Rounding / Special Math (100% GPU-native CPU & CUDA)
# ---------------------------------------------------------------------------

def _synop_maximum(a: SynopTensor, b: SynopTensor) -> SynopTensor:
    """Exact GPU-native elementwise maximum: `b + relu(a - b)`."""
    a32, a_dt = _as_f32_if_needed(a, allow_half=False)
    b32 = b.cast("float32")
    diff = _compute.binary_broadcast(a32, b32, "sub")
    pos = _compute.activation(diff, "relu", 0.0)
    return _cast_back(_compute.binary_broadcast(b32, pos, "add"), a_dt)


def _synop_minimum(a: SynopTensor, b: SynopTensor) -> SynopTensor:
    """Exact GPU-native elementwise minimum: `a - relu(a - b)`."""
    a32, a_dt = _as_f32_if_needed(a, allow_half=False)
    b32 = b.cast("float32")
    diff = _compute.binary_broadcast(a32, b32, "sub")
    pos = _compute.activation(diff, "relu", 0.0)
    return _cast_back(_compute.binary_broadcast(a32, pos, "sub"), a_dt)


def _synop_trunc(x: SynopTensor) -> SynopTensor:
    """GPU-native truncation toward zero: `sign(x) * floor(abs(x))`."""
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    sgn = x32.sign()
    mag = _compute.unary_math(x32, "abs", 0.0, 0.0).floor()
    return _cast_back(_compute.binary_broadcast(sgn, mag, "mul"), x_dt)


def _synop_erf(x: SynopTensor) -> SynopTensor:
    """GPU-native Abramowitz-Stegun 7.1.26 error function (max abs err <= 1.5e-7)."""
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    sgn = x32.sign()
    ax = _compute.unary_math(x32, "abs", 0.0, 0.0)
    one = _synop_scalar_tensor(1.0, x32)
    p = _synop_scalar_tensor(0.3275911, x32)
    t = _compute.binary_broadcast(one, _compute.binary_broadcast(one, _compute.binary_broadcast(p, ax, "mul"), "add"), "div")
    # Horner polynomial: ((((a5*t + a4)*t + a3)*t + a2)*t + a1)*t
    poly = _synop_scalar_tensor(1.061405429, x32)
    for c in (-1.453152027, 1.421413741, -0.284496736, 0.254829592):
        poly = _compute.binary_broadcast(_compute.binary_broadcast(poly, t, "mul"), _synop_scalar_tensor(c, x32), "add")
    poly = _compute.binary_broadcast(poly, t, "mul")
    neg_x2 = _compute.unary_math(_compute.binary_broadcast(ax, ax, "mul"), "neg", 0.0, 0.0)
    exp_term = _compute.unary_math(neg_x2, "exp", 0.0, 0.0)
    mag = _compute.binary_broadcast(one, _compute.binary_broadcast(poly, exp_term, "mul"), "sub")
    return _cast_back(_compute.binary_broadcast(sgn, mag, "mul"), x_dt)


def _synop_tan(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    return _cast_back(_compute.binary_broadcast(_compute.unary_math(x32, "sin", 0.0, 0.0), _compute.unary_math(x32, "cos", 0.0, 0.0), "div"), x_dt)


def _synop_sinh(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    ep = _compute.unary_math(x32, "exp", 0.0, 0.0)
    em = _compute.unary_math(_compute.unary_math(x32, "neg", 0.0, 0.0), "exp", 0.0, 0.0)
    return _cast_back(_compute.binary_broadcast(_compute.binary_broadcast(ep, em, "sub"), _synop_scalar_tensor(0.5, x32), "mul"), x_dt)


def _synop_cosh(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    ep = _compute.unary_math(x32, "exp", 0.0, 0.0)
    em = _compute.unary_math(_compute.unary_math(x32, "neg", 0.0, 0.0), "exp", 0.0, 0.0)
    return _cast_back(_compute.binary_broadcast(_compute.binary_broadcast(ep, em, "add"), _synop_scalar_tensor(0.5, x32), "mul"), x_dt)


def _synop_log_sigmoid(x: SynopTensor) -> SynopTensor:
    x32, x_dt = _as_f32_if_needed(x, allow_half=False)
    neg_x = _compute.unary_math(x32, "neg", 0.0, 0.0)
    return _cast_back(_compute.unary_math(_synop_softplus(neg_x, 1.0, 20.0), "neg", 0.0, 0.0), x_dt)


def _synop_rpow(base_val: float, exp_s: SynopTensor) -> SynopTensor:
    """Computes `base_val ** exp_s = exp(exp_s * log(base_val))` for `base_val > 0`."""
    e32, e_dt = _as_f32_if_needed(exp_s, allow_half=False)
    log_b = _synop_scalar_tensor(math.log(float(base_val)), e32)
    return _cast_back(_compute.unary_math(_compute.binary_broadcast(e32, log_b, "mul"), "exp", 0.0, 0.0), e_dt)


def _synop_polar(abs_t: Any, angle_t: Any, torch: Any) -> Any:
    """Pure-SynOP `torch.polar(abs, angle) = abs * cos(angle) + i * abs * sin(angle)`."""
    as_, a_sh, a_dt = _pt_to_synop(abs_t, torch)
    ths, th_sh, _ = _pt_to_synop(angle_t, torch)
    a32 = as_.cast("float32")
    th32 = ths.cast("float32")
    re = _compute.binary_broadcast(a32, _compute.unary_math(th32, "cos", 0.0, 0.0), "mul")
    im = _compute.binary_broadcast(a32, _compute.unary_math(th32, "sin", 0.0, 0.0), "mul")
    re_pt = _synop_to_pt(re, torch, target_shape=a_sh if len(a_sh) >= len(th_sh) else th_sh, target_dtype=a_dt)
    im_pt = _synop_to_pt(im, torch, target_shape=re_pt.shape, target_dtype=a_dt)
    return torch.view_as_complex(torch.stack([re_pt, im_pt], dim=-1).contiguous())


# ---------------------------------------------------------------------------
# ConvTranspose 1D / 2D (including groups > 1 via SynOP cat_dim)
# ---------------------------------------------------------------------------

def _synop_conv_transpose2d_grouped(
    x: SynopTensor,
    w: SynopTensor,
    bias: Optional[SynopTensor],
    stride: Sequence[int],
    padding: Sequence[int],
    output_padding: Sequence[int],
    groups: int,
) -> SynopTensor:
    x32, x_orig = _as_f32_if_needed(x, allow_half=False)
    w32 = w.cast("float32")
    b32 = bias.cast("float32") if bias is not None else None
    st = (int(stride[0]), int(stride[1]))
    pd = (int(padding[0]), int(padding[1]))
    op = (int(output_padding[0]), int(output_padding[1]))
    if int(groups) == 1:
        ys = _core.conv_transpose2d(x32, w32, b32, st, pd, op)
        return _cast_back(ys, x_orig)
    g = int(groups)
    xs_g = x32.chunk(g, 1)
    ws_g = w32.chunk(g, 0)
    bs_g = b32.chunk(g, 0) if b32 is not None else [None] * g
    outs = [
        _core.conv_transpose2d(xg.contiguous(), wg.contiguous(), bg.contiguous() if bg is not None else None, st, pd, op)
        for xg, wg, bg in zip(xs_g, ws_g, bs_g)
    ]
    return _cast_back(_compute.cat_dim(outs, 1), x_orig)


def _synop_conv_transpose1d(
    x: SynopTensor,
    w: SynopTensor,
    bias: Optional[SynopTensor],
    stride: int,
    padding: int,
    output_padding: int,
    groups: int,
) -> SynopTensor:
    """GPU-native ConvTranspose1d via 4D promotion `[N, C, 1, L]` -> `_core.conv_transpose2d`."""
    x_sh = [int(d) for d in x.shape]
    w_sh = [int(d) for d in w.shape]
    x4 = x.reshape([x_sh[0], x_sh[1], 1, x_sh[2]])
    w4 = w.reshape([w_sh[0], w_sh[1], 1, w_sh[2]])
    y4 = _synop_conv_transpose2d_grouped(x4, w4, bias, (1, stride), (0, padding), (0, output_padding), groups)
    y_sh = [int(d) for d in y4.shape]
    return y4.reshape([y_sh[0], y_sh[1], y_sh[3]])


# ---------------------------------------------------------------------------
# Pure-SynOP Multi-Layer Recurrent Networks (LSTM / GRU / RNN, Uni & Bidir)
# ---------------------------------------------------------------------------

def _synop_lstm(
    inp: Any,
    hx: Tuple[Any, Any],
    params: Sequence[Any],
    has_biases: bool,
    num_layers: int,
    bidirectional: bool,
    batch_first: bool,
    torch: Any,
) -> Tuple[Any, Any, Any]:
    """Pure-SynOP multi-layer uni/bidirectional LSTM (CPU & CUDA)."""
    is_batched = inp.ndim == 3
    x_pt = inp if is_batched else inp.unsqueeze(0 if batch_first else 1)
    if batch_first:
        x_pt = x_pt.transpose(0, 1).contiguous()
    seq_len, batch_sz, _ = [int(d) for d in x_pt.shape]
    h0_pt, c0_pt = hx
    if not is_batched:
        h0_pt = h0_pt.unsqueeze(1)
        c0_pt = c0_pt.unsqueeze(1)
    num_dirs = 2 if bidirectional else 1
    step_p = 4 if has_biases else 2
    dt = x_pt.dtype

    layer_in_s = _pt_to_synop(x_pt, torch)[0]
    h_outs: List[SynopTensor] = []
    c_outs: List[SynopTensor] = []

    p_idx = 0
    for layer in range(num_layers):
        dir_seq_outs: List[SynopTensor] = []
        for d_idx in range(num_dirs):
            w_ih = _pt_to_synop(params[p_idx], torch)[0]
            w_hh = _pt_to_synop(params[p_idx + 1], torch)[0]
            if has_biases:
                b_ih = _pt_to_synop(params[p_idx + 2], torch)[0]
                b_hh = _pt_to_synop(params[p_idx + 3], torch)[0]
                b_tot = _synop_binary(b_ih, b_hh, "add")
            else:
                b_tot = None
            p_idx += step_p

            state_idx = layer * num_dirs + d_idx
            h_t = _pt_to_synop(h0_pt[state_idx], torch)[0]
            c_t = _pt_to_synop(c0_pt[state_idx], torch)[0]

            # Precompute input projection across all timesteps in ONE batched GEMM!
            x_proj_all = _synop_linear(layer_in_s, w_ih, b_tot)  # [T, B, 4*H]
            t_range = range(seq_len - 1, -1, -1) if d_idx == 1 else range(seq_len)
            seq_steps: List[SynopTensor] = []
            for t in t_range:
                xt_proj = x_proj_all.narrow(0, t, 1).squeeze(0).contiguous()
                gates = _synop_binary(xt_proj, _synop_linear(h_t, w_hh, None), "add")
                gi, gf, gg, go = [g.contiguous() for g in gates.chunk(4, -1)]
                i_g = _synop_activation(gi, "sigmoid", 0.0)
                f_g = _synop_activation(gf, "sigmoid", 0.0)
                g_g = _synop_activation(gg, "tanh", 0.0)
                o_g = _synop_activation(go, "sigmoid", 0.0)
                c_t = _synop_binary(_synop_binary(f_g, c_t, "mul"), _synop_binary(i_g, g_g, "mul"), "add")
                h_t = _synop_binary(o_g, _synop_activation(c_t, "tanh", 0.0), "mul")
                seq_steps.append(h_t.unsqueeze(0))
            if d_idx == 1:
                seq_steps.reverse()
            dir_seq_outs.append(_compute.cat_dim(seq_steps, 0) if len(seq_steps) > 1 else seq_steps[0])
            h_outs.append(h_t.unsqueeze(0))
            c_outs.append(c_t.unsqueeze(0))
        layer_in_s = _compute.cat_dim(dir_seq_outs, -1) if num_dirs == 2 else dir_seq_outs[0]

    out_s = layer_in_s.transpose(0, 1).contiguous() if batch_first else layer_in_s
    hn_s = _compute.cat_dim(h_outs, 0) if len(h_outs) > 1 else h_outs[0]
    cn_s = _compute.cat_dim(c_outs, 0) if len(c_outs) > 1 else c_outs[0]

    out_pt = _synop_to_pt(out_s, torch, target_dtype=dt)
    hn_pt = _synop_to_pt(hn_s, torch, target_dtype=dt)
    cn_pt = _synop_to_pt(cn_s, torch, target_dtype=dt)
    if not is_batched:
        out_pt = out_pt.squeeze(0 if batch_first else 1)
        hn_pt = hn_pt.squeeze(1)
        cn_pt = cn_pt.squeeze(1)
    return out_pt, hn_pt, cn_pt


def _synop_gru(
    inp: Any,
    h0_pt: Any,
    params: Sequence[Any],
    has_biases: bool,
    num_layers: int,
    bidirectional: bool,
    batch_first: bool,
    torch: Any,
) -> Tuple[Any, Any]:
    """Pure-SynOP multi-layer uni/bidirectional GRU (CPU & CUDA)."""
    is_batched = inp.ndim == 3
    x_pt = inp if is_batched else inp.unsqueeze(0 if batch_first else 1)
    if batch_first:
        x_pt = x_pt.transpose(0, 1).contiguous()
    seq_len = int(x_pt.shape[0])
    if not is_batched:
        h0_pt = h0_pt.unsqueeze(1)
    num_dirs = 2 if bidirectional else 1
    step_p = 4 if has_biases else 2
    dt = x_pt.dtype

    layer_in_s = _pt_to_synop(x_pt, torch)[0]
    h_outs: List[SynopTensor] = []

    p_idx = 0
    for layer in range(num_layers):
        dir_seq_outs: List[SynopTensor] = []
        for d_idx in range(num_dirs):
            w_ih = _pt_to_synop(params[p_idx], torch)[0]
            w_hh = _pt_to_synop(params[p_idx + 1], torch)[0]
            b_ih = _pt_to_synop(params[p_idx + 2], torch)[0] if has_biases else None
            b_hh = _pt_to_synop(params[p_idx + 3], torch)[0] if has_biases else None
            p_idx += step_p

            h_t = _pt_to_synop(h0_pt[layer * num_dirs + d_idx], torch)[0]
            x_proj_all = _synop_linear(layer_in_s, w_ih, b_ih)  # [T, B, 3*H]
            t_range = range(seq_len - 1, -1, -1) if d_idx == 1 else range(seq_len)
            seq_steps: List[SynopTensor] = []
            one = _synop_scalar_tensor(1.0, h_t)
            for t in t_range:
                xi = x_proj_all.narrow(0, t, 1).squeeze(0).contiguous()
                hi = _synop_linear(h_t, w_hh, b_hh)
                xr, xz, xn = [c.contiguous() for c in xi.chunk(3, -1)]
                hr, hz, hn = [c.contiguous() for c in hi.chunk(3, -1)]
                r_g = _synop_activation(_synop_binary(xr, hr, "add"), "sigmoid", 0.0)
                z_g = _synop_activation(_synop_binary(xz, hz, "add"), "sigmoid", 0.0)
                n_g = _synop_activation(_synop_binary(xn, _synop_binary(r_g, hn, "mul"), "add"), "tanh", 0.0)
                one_m_z = _synop_binary(one, z_g, "sub")
                h_t = _synop_binary(_synop_binary(one_m_z, n_g, "mul"), _synop_binary(z_g, h_t, "mul"), "add")
                seq_steps.append(h_t.unsqueeze(0))
            if d_idx == 1:
                seq_steps.reverse()
            dir_seq_outs.append(_compute.cat_dim(seq_steps, 0) if len(seq_steps) > 1 else seq_steps[0])
            h_outs.append(h_t.unsqueeze(0))
        layer_in_s = _compute.cat_dim(dir_seq_outs, -1) if num_dirs == 2 else dir_seq_outs[0]

    out_s = layer_in_s.transpose(0, 1).contiguous() if batch_first else layer_in_s
    hn_s = _compute.cat_dim(h_outs, 0) if len(h_outs) > 1 else h_outs[0]
    out_pt = _synop_to_pt(out_s, torch, target_dtype=dt)
    hn_pt = _synop_to_pt(hn_s, torch, target_dtype=dt)
    if not is_batched:
        out_pt = out_pt.squeeze(0 if batch_first else 1)
        hn_pt = hn_pt.squeeze(1)
    return out_pt, hn_pt


def _synop_bernoulli(probs: SynopTensor) -> SynopTensor:
    """GPU-native Bernoulli sampling via Rust `Tensor.uniform_`."""
    p32, p_dt = _as_f32_if_needed(probs, allow_half=False)
    u = SynopTensor.zeros(list(p32.shape), device=str(p32.device)).uniform_(0.0, 1.0)
    # u < p  <=>  relu(sign(p - u))
    mask = _compute.activation(_compute.binary_broadcast(p32, u, "sub").sign(), "relu", 0.0)
    return _cast_back(mask, p_dt)


def _synop_dropout_mask(shape: Sequence[int], p: float, device_str: str) -> SynopTensor:
    """Generates scaled inverted-dropout mask (`1/(1-p)` where `u >= p`, else `0`) natively on SynOP."""
    u = SynopTensor.zeros([int(d) for d in shape], device=device_str).uniform_(0.0, 1.0)
    p_t = _synop_scalar_tensor(float(p), u)
    keep = _compute.activation(_compute.binary_broadcast(u, p_t, "sub").sign(), "relu", 0.0)
    return _compute.binary_broadcast(keep, _synop_scalar_tensor(1.0 / max(1.0 - float(p), 1e-12), u), "mul")


def _synop_multinomial(probs_pt: Any, num_samples: int, replacement: bool, torch: Any) -> Any:
    """Exact GPU-native multinomial sampling via Gumbel-TopK (without replacement) / Gumbel-Max (with replacement)."""
    is_1d = probs_pt.ndim == 1
    p2d = probs_pt.unsqueeze(0) if is_1d else probs_pt
    b_sz, k_sz = int(p2d.shape[0]), int(p2d.shape[1])
    ps = _pt_to_synop(p2d, torch)[0].cast("float32")
    dev = str(ps.device)
    # Mask zero-weight entries to -1e30 so they are never drawn over positive-weight entries
    pos_clamped = _compute.unary_math(ps, "clamp", 1e-38, 3.4028234e38)
    log_p = _compute.unary_math(pos_clamped, "log", 0.0, 0.0)
    is_pos = _compute.activation(ps.sign(), "relu", 0.0)  # 1 if p > 0 else 0
    neg_big = _synop_scalar_tensor(-1e30, ps)
    one = _synop_scalar_tensor(1.0, ps)
    masked_log_p = _compute.binary_broadcast(
        _compute.binary_broadcast(is_pos, log_p, "mul"),
        _compute.binary_broadcast(_compute.binary_broadcast(one, is_pos, "sub"), neg_big, "mul"),
        "add",
    )
    if not replacement:
        u = SynopTensor.zeros([b_sz, k_sz], device=dev).uniform_(1e-7, 1.0 - 1e-7)
        neg_log_u = _compute.unary_math(_compute.unary_math(u, "log", 0.0, 0.0), "neg", 0.0, 0.0)
        gumbel = _compute.unary_math(_compute.unary_math(neg_log_u, "log", 0.0, 0.0), "neg", 0.0, 0.0)
        keys = _synop_to_pt(_compute.binary_broadcast(masked_log_p, gumbel, "add"), torch, target_shape=(b_sz, k_sz))
        idx = torch.topk(keys, int(num_samples), dim=-1).indices.to(torch.int64)
    else:
        u = SynopTensor.zeros([b_sz, int(num_samples), k_sz], device=dev).uniform_(1e-7, 1.0 - 1e-7)
        neg_log_u = _compute.unary_math(_compute.unary_math(u, "log", 0.0, 0.0), "neg", 0.0, 0.0)
        gumbel = _compute.unary_math(_compute.unary_math(neg_log_u, "log", 0.0, 0.0), "neg", 0.0, 0.0)
        keys = _synop_to_pt(
            _compute.binary_broadcast(masked_log_p.reshape([b_sz, 1, k_sz]), gumbel, "add"),
            torch,
            target_shape=(b_sz, int(num_samples), k_sz),
        )
        idx = torch.argmax(keys, dim=-1).to(torch.int64)
    return idx.squeeze(0) if is_1d else idx


def _synop_fft_nd(x_pt: Any, dims: Sequence[int], inverse: bool, norm: Optional[str], torch: Any) -> Any:
    """Pure-SynOP N-D complex FFT/IFFT via `_core.fft.fft` / `fft2` (CPU & CUDA cuFFT)."""
    if x_pt.is_complex():
        x_ri = torch.view_as_real(x_pt.contiguous()).float()
        real_dt = x_pt.real.dtype
    else:
        xf = x_pt.float()
        x_ri = torch.stack([xf, torch.zeros_like(xf)], dim=-1).contiguous()
        real_dt = x_pt.dtype
    rank = x_pt.ndim
    norm_dims = [_norm_dim(int(d), rank) for d in dims]
    cur = _pt_to_synop(x_ri, torch)[0]

    # Fast 2D path when transforming last 2 axes
    if len(norm_dims) == 2 and set(norm_dims) == {rank - 2, rank - 1}:
        cur = _core.fft.ifft2(cur) if inverse else _core.fft.fft2(cur)
        total_n = int(x_pt.shape[rank - 2]) * int(x_pt.shape[rank - 1])
    else:
        total_n = 1
        for d in norm_dims:
            total_n *= int(x_pt.shape[d])
            if d != rank - 1:
                perm = list(range(rank + 1))
                perm[d], perm[rank - 1] = perm[rank - 1], perm[d]
                cur = cur.permute(perm).contiguous()
            cur = _core.fft.ifft(cur) if inverse else _core.fft.fft(cur)
            if d != rank - 1:
                cur = cur.permute(perm).contiguous()

    # PyTorch norm convention: _core.fft.fft is unnormalized; _core.fft.ifft already divides by N.
    n_mode = (norm or "backward").lower()
    scale = 1.0
    if not inverse:
        if n_mode == "forward":
            scale = 1.0 / float(total_n)
        elif n_mode == "ortho":
            scale = 1.0 / math.sqrt(float(total_n))
    else:
        if n_mode == "forward":
            scale = float(total_n)
        elif n_mode == "ortho":
            scale = math.sqrt(float(total_n))
    if scale != 1.0:
        cur = _compute.binary_broadcast(cur, _synop_scalar_tensor(scale, cur), "mul")

    out_ri = _synop_to_pt(cur, torch, target_shape=tuple(int(s) for s in x_pt.shape) + (2,), target_dtype=real_dt)
    return torch.view_as_complex(out_ri.contiguous())


def _synop_rfft_1d(x_pt: Any, dim: int, norm: Optional[str], torch: Any) -> Any:
    rank = x_pt.ndim
    d = _norm_dim(int(dim), rank)
    xs, _, x_dt = _pt_to_synop(x_pt, torch)
    cur = xs.cast("float32")
    if d != rank - 1:
        perm = list(range(rank))
        perm[d], perm[rank - 1] = perm[rank - 1], perm[d]
        cur = cur.permute(perm).contiguous()
    out = _core.fft.rfft(cur)
    n_len = int(x_pt.shape[d])
    n_mode = (norm or "backward").lower()
    if n_mode == "forward":
        out = _compute.binary_broadcast(out, _synop_scalar_tensor(1.0 / float(n_len), out), "mul")
    elif n_mode == "ortho":
        out = _compute.binary_broadcast(out, _synop_scalar_tensor(1.0 / math.sqrt(float(n_len)), out), "mul")
    if d != rank - 1:
        perm_c = list(range(rank + 1))
        perm_c[d], perm_c[rank - 1] = perm_c[rank - 1], perm_c[d]
        out = out.permute(perm_c).contiguous()
    return torch.view_as_complex(_synop_to_pt(out, torch, target_dtype=x_dt).contiguous())


def _synop_irfft_1d(x_pt: Any, n: Optional[int], dim: int, norm: Optional[str], torch: Any) -> Any:
    rank = x_pt.ndim
    d = _norm_dim(int(dim), rank)
    x_ri = torch.view_as_real(x_pt.contiguous()).float() if x_pt.is_complex() else torch.stack([x_pt.float(), torch.zeros_like(x_pt.float())], dim=-1)
    real_dt = x_pt.real.dtype if x_pt.is_complex() else x_pt.dtype
    cur = _pt_to_synop(x_ri, torch)[0]
    if d != rank - 1:
        perm_c = list(range(rank + 1))
        perm_c[d], perm_c[rank - 1] = perm_c[rank - 1], perm_c[d]
        cur = cur.permute(perm_c).contiguous()
    out = _core.fft.irfft(cur, n)
    out_n = int(out.shape[-1])
    n_mode = (norm or "backward").lower()
    if n_mode == "forward":
        out = _compute.binary_broadcast(out, _synop_scalar_tensor(float(out_n), out), "mul")
    elif n_mode == "ortho":
        out = _compute.binary_broadcast(out, _synop_scalar_tensor(math.sqrt(float(out_n)), out), "mul")
    if d != rank - 1:
        perm = list(range(rank))
        perm[d], perm[rank - 1] = perm[rank - 1], perm[d]
        out = out.permute(perm).contiguous()
    return _synop_to_pt(out, torch, target_dtype=real_dt)


def _synop_cosine_similarity(x1: SynopTensor, x2: SynopTensor, dim: int, eps: float) -> SynopTensor:
    x1_32, dt = _as_f32_if_needed(x1, allow_half=False)
    x2_32 = x2.cast("float32")
    num = _synop_reduce(_compute.binary_broadcast(x1_32, x2_32, "mul"), "sum", dim, False)
    n1 = _synop_norm(x1_32, 2.0, dim, False)
    n2 = _synop_norm(x2_32, 2.0, dim, False)
    denom = _compute.unary_math(_compute.binary_broadcast(n1, n2, "mul"), "clamp", float(eps), 3.4028234e38)
    return _cast_back(_compute.binary_broadcast(num, denom, "div"), dt)


def _synop_cdist(x1: SynopTensor, x2: SynopTensor, p: float) -> SynopTensor:
    """Pure-SynOP GPU-native batched pairwise p-norm distance (`torch.cdist`)."""
    x1_32, dt = _as_f32_if_needed(x1, allow_half=False)
    x2_32 = x2.cast("float32")
    if float(p) == 2.0:
        n1 = _synop_reduce(_compute.binary_broadcast(x1_32, x1_32, "mul"), "sum", -1, True)
        n2 = _synop_reduce(_compute.binary_broadcast(x2_32, x2_32, "mul"), "sum", -1, True).transpose(-2, -1)
        cross = _compute.binary_broadcast(_synop_matmul(x1_32, x2_32.transpose(-2, -1)), _synop_scalar_tensor(-2.0, x1_32), "mul")
        dist2 = _compute.binary_broadcast(_compute.binary_broadcast(n1, n2, "add"), cross, "add")
        ys = _compute.unary_math(_compute.unary_math(dist2, "clamp", 0.0, 3.4028234e38), "sqrt", 0.0, 0.0)
        return _cast_back(ys, dt)
    # General Lp distance via broadcast subtraction `[..., P, 1, M] - [..., 1, R, M]`
    s1 = [int(d) for d in x1_32.shape]
    s2 = [int(d) for d in x2_32.shape]
    diff = _compute.binary_broadcast(
        x1_32.reshape(s1[:-1] + [1, s1[-1]]),
        x2_32.reshape(s2[:-2] + [1, s2[-2], s2[-1]]),
        "sub",
    )
    return _cast_back(_synop_norm(diff, float(p), -1, False), dt)


def _synop_wkv_forward(
    w_pt: Any,
    u_pt: Any,
    k_pt: Any,
    v_pt: Any,
    output_pt: Any,
    state_pt: Optional[Any],
    torch: Any,
) -> None:
    """Pure-SynOP GPU-native WKV linear-attention recurrence (writes `output_pt` and optional `state_pt` in-place)."""
    b_sz, seq_len, hidden = [int(d) for d in k_pt.shape]
    w_s = _pt_to_synop(w_pt, torch)[0].cast("float32").reshape([1, hidden])
    u_s = _pt_to_synop(u_pt, torch)[0].cast("float32").reshape([1, hidden])
    k_s = _pt_to_synop(k_pt, torch)[0].cast("float32")
    v_s = _pt_to_synop(v_pt, torch)[0].cast("float32")
    dev = str(k_s.device)
    if state_pt is not None:
        st_s = _pt_to_synop(state_pt, torch)[0].cast("float32")
        num_s = st_s.narrow(2, 0, 1).squeeze(2).contiguous()
        den_s = st_s.narrow(2, 1, 1).squeeze(2).contiguous()
        max_s = st_s.narrow(2, 2, 1).squeeze(2).contiguous()
    else:
        num_s = SynopTensor.zeros([b_sz, hidden], device=dev)
        den_s = SynopTensor.zeros([b_sz, hidden], device=dev)
        max_s = _synop_scalar_tensor(-1e38, num_s).expand([b_sz, hidden]).contiguous()

    y_steps: List[SynopTensor] = []
    for t in range(seq_len):
        kt = k_s.narrow(1, t, 1).squeeze(1).contiguous()
        vt = v_s.narrow(1, t, 1).squeeze(1).contiguous()
        ku = _compute.binary_broadcast(kt, u_s, "add")
        p = _synop_maximum(max_s, ku)
        e1 = _compute.unary_math(_compute.binary_broadcast(max_s, p, "sub"), "exp", 0.0, 0.0)
        e2 = _compute.unary_math(_compute.binary_broadcast(ku, p, "sub"), "exp", 0.0, 0.0)
        num_o = _compute.binary_broadcast(_compute.binary_broadcast(e1, num_s, "mul"), _compute.binary_broadcast(e2, vt, "mul"), "add")
        den_o = _compute.binary_broadcast(_compute.binary_broadcast(e1, den_s, "mul"), e2, "add")
        y_steps.append(_compute.binary_broadcast(num_o, den_o, "div").unsqueeze(1))

        mw = _compute.binary_broadcast(max_s, w_s, "add")
        p2 = _synop_maximum(mw, kt)
        e1s = _compute.unary_math(_compute.binary_broadcast(mw, p2, "sub"), "exp", 0.0, 0.0)
        e2s = _compute.unary_math(_compute.binary_broadcast(kt, p2, "sub"), "exp", 0.0, 0.0)
        num_s = _compute.binary_broadcast(_compute.binary_broadcast(e1s, num_s, "mul"), _compute.binary_broadcast(e2s, vt, "mul"), "add")
        den_s = _compute.binary_broadcast(_compute.binary_broadcast(e1s, den_s, "mul"), e2s, "add")
        max_s = p2

    y_all = _compute.cat_dim(y_steps, 1) if len(y_steps) > 1 else y_steps[0]
    output_pt.copy_(_synop_to_pt(y_all, torch, target_shape=output_pt.shape, target_dtype=output_pt.dtype))
    if state_pt is not None:
        st_out = _compute.cat_dim([num_s.unsqueeze(2), den_s.unsqueeze(2), max_s.unsqueeze(2)], 2)
        state_pt.copy_(_synop_to_pt(st_out, torch, target_shape=state_pt.shape, target_dtype=state_pt.dtype))


__all__ = [
    "_synop_bernoulli",
    "_synop_cdist",
    "_synop_conv_transpose1d",
    "_synop_conv_transpose2d_grouped",
    "_synop_cosh",
    "_synop_cosine_similarity",
    "_synop_dropout_mask",
    "_synop_erf",
    "_synop_fft_nd",
    "_synop_gru",
    "_synop_irfft_1d",
    "_synop_log_sigmoid",
    "_synop_lstm",
    "_synop_maximum",
    "_synop_minimum",
    "_synop_multinomial",
    "_synop_polar",
    "_synop_rfft_1d",
    "_synop_rpow",
    "_synop_sinh",
    "_synop_tan",
    "_synop_trunc",
    "_synop_wkv_forward",
]
