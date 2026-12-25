"""Differentiable Extended Architecture Ops (`synop.functional_ext`) wired into `AnalysisEngine`.

Every op automatically dispatches to its fused CPU/CUDA forward kernel and, when executed inside
`synop.tape()` / `synop.analysis_engine()`, registers a first-class `Tape` boundary VJP backed by
its native CPU/CUDA backward kernel so `loss.backward()` computes exact gradients end-to-end.
"""

from __future__ import annotations

from typing import Any

import synop._core as _core
from synop.analysis import custom_vjp
from synop.functional import _should_track, _to_raw


def adaln_zero(x: Any, shift: Any, scale: Any, gate: Any, residual: Any = None, eps: float = 1e-6) -> Any:
    """Differentiable DiT / Flux / SD3 AdaLN-Zero."""
    xr, shr, scr, gtr = _to_raw(x), _to_raw(shift), _to_raw(scale), _to_raw(gate)
    rr = _to_raw(residual) if residual is not None else None
    out = _core.adaln_zero(xr, shr, scr, gtr, rr, eps)
    if not _should_track(x, shift, scale, gate, *( [residual] if residual is not None else [] )):
        return out
    inputs = [x, shift, scale, gate] + ([residual] if residual is not None else [])

    def _vjp(grad_out):
        dx, dsh, dsc, dgt = _core.adaln_zero_bwd(grad_out, xr, shr, scr, gtr, eps)
        if residual is not None:
            return [dx, dsh, dsc, dgt, grad_out]
        return [dx, dsh, dsc, dgt]

    return custom_vjp(inputs, out, _vjp)


def mrope_3d(x: Any, pos_t: Any, pos_h: Any, pos_w: Any, theta: float = 10000.0) -> Any:
    """Differentiable 3D Multimodal RoPE (Qwen2.5-VL / Flux / Wan2.1)."""
    xr, pt, ph, pw = _to_raw(x), _to_raw(pos_t), _to_raw(pos_h), _to_raw(pos_w)
    out = _core.mrope_3d(xr, pt, ph, pw, theta)
    if not _should_track(x):
        return out
    return custom_vjp([x], out, lambda go: [_core.mrope_3d_bwd(go, pt, ph, pw, theta)])


def roi_align_2d(
    feat: Any,
    rois: Any,
    out_h: int,
    out_w: int,
    spatial_scale: float = 1.0,
    sampling_ratio: int = 2,
) -> Any:
    """Differentiable 2D RoIAlign."""
    fr, rr = _to_raw(feat), _to_raw(rois)
    n, c, h, w = [int(d) for d in fr.shape]
    out = _core.roi_align_2d(fr, rr, out_h, out_w, spatial_scale, sampling_ratio)
    if not _should_track(feat):
        return out
    return custom_vjp(
        [feat],
        out,
        lambda go: [_core.roi_align_2d_bwd(go, rr, n, c, h, w, spatial_scale, sampling_ratio)],
    )


def causal_conv3d(
    x: Any,
    weight: Any,
    bias: Any = None,
    stride: tuple[int, int, int] = (1, 1, 1),
    spatial_padding: tuple[int, int] = (1, 1),
) -> Any:
    """Differentiable Causal 3D Convolution (Sora / Wan2.1 / CogVideoX)."""
    xr, wr = _to_raw(x), _to_raw(weight)
    br = _to_raw(bias) if bias is not None else None
    out = _core.causal_conv3d(xr, wr, br, stride, spatial_padding)
    if not _should_track(x, weight, *([bias] if bias is not None else [])):
        return out
    has_bias = bias is not None
    inputs = [x, weight] + ([bias] if has_bias else [])

    def _vjp(go):
        dx, dw, db = _core.causal_conv3d_bwd(go, xr, wr, has_bias, stride, spatial_padding)
        return [dx, dw, db] if has_bias else [dx, dw]

    return custom_vjp(inputs, out, _vjp)


def patchify_3d(x: Any, pt: int, ph: int, pw: int) -> Any:
    """Differentiable 3D Patchify."""
    xr = _to_raw(x)
    _, _, t_dim, h_dim, w_dim = [int(d) for d in xr.shape]
    out = _core.patchify_3d(xr, pt, ph, pw)
    if not _should_track(x):
        return out
    return custom_vjp([x], out, lambda go: [_core.patchify_3d_bwd(go, t_dim, h_dim, w_dim, pt, ph, pw)])


def conformer_conv_module(x: Any, pw1_w: Any, dw_w: Any, pw2_w: Any) -> Any:
    """Differentiable Conformer Convolution Module (Pointwise+GLU -> Depthwise1d+SiLU -> Pointwise)."""
    xr, p1, dw, p2 = _to_raw(x), _to_raw(pw1_w), _to_raw(dw_w), _to_raw(pw2_w)
    out = _core.conformer_conv_module(xr, p1, dw, p2)
    if not _should_track(x, pw1_w, dw_w, pw2_w):
        return out
    return custom_vjp(
        [x, pw1_w, dw_w, pw2_w],
        out,
        lambda go: list(_core.conformer_conv_module_bwd(go, xr, p1, dw, p2)),
    )


def ctc_loss(
    log_probs: Any,
    targets: Any,
    input_lengths: Any,
    target_lengths: Any,
    blank: int = 0,
    reduction: str = "mean",
    zero_infinity: bool = False,
) -> Any:
    """Differentiable GPU/CPU CTC Loss (tracked on Tape; supports `none`/`mean`/`sum` reduction)."""
    lp, tg, il, tl = _to_raw(log_probs), _to_raw(targets), _to_raw(input_lengths), _to_raw(target_lengths)
    if not _should_track(log_probs):
        loss_vec = _core.ctc_loss_gpu(lp, tg, il, tl, blank)
    else:
        loss_vec_raw, dlp = _core.ctc_loss_bwd(lp, tg, il, tl, blank)

        def _vjp(go):
            t_dim, b, v_dim = [int(d) for d in dlp.shape]
            return [dlp * go.reshape([1, b, 1]).repeat([t_dim, 1, v_dim])]

        loss_vec = custom_vjp([log_probs], loss_vec_raw, _vjp)
    if zero_infinity and isinstance(loss_vec, _core.Tensor):
        is_inf = loss_vec.isinf()
        loss_vec = _core.where(is_inf, _core.Tensor.zeros(list(loss_vec.shape), device=loss_vec.device), loss_vec)
    if reduction == "sum":
        return loss_vec.sum()
    if reduction == "mean":
        return loss_vec.mean()
    return loss_vec


def gnn_segment_softmax(scores: Any, seg_ids: Any, num_segments: int) -> Any:
    """Differentiable GNN Segment Softmax."""
    sr, seg = _to_raw(scores), _to_raw(seg_ids)
    out = _core.gnn_segment_softmax(sr, seg, num_segments)
    if not _should_track(scores):
        return out
    return custom_vjp(
        [scores],
        out,
        lambda go: [_core.gnn_segment_softmax_bwd(go, out, seg, num_segments)],
    )


def fno2d_spectral_conv(x: Any, w_re: Any, w_im: Any) -> Any:
    """Differentiable 2D Fourier Neural Operator (FNO2D) Spectral Convolution."""
    xr, wr, wi = _to_raw(x), _to_raw(w_re), _to_raw(w_im)
    out = _core.fno2d_spectral_conv(xr, wr, wi)
    if not _should_track(x, w_re, w_im):
        return out
    return custom_vjp(
        [x, w_re, w_im],
        out,
        lambda go: list(_core.fno2d_spectral_conv_bwd(go, xr, wr, wi)),
    )


def gla(q: Any, k: Any, v: Any, g: Any) -> Any:
    """Differentiable Gated Linear Attention (GLA)."""
    qr, kr, vr, gr = _to_raw(q), _to_raw(k), _to_raw(v), _to_raw(g)
    res = _core.gla(qr, kr, vr, gr)
    out = res[0] if isinstance(res, tuple) else res
    if not _should_track(q, k, v, g):
        return out
    return custom_vjp([q, k, v, g], out, lambda go: list(_core.gla_bwd(go, qr, kr, vr, gr)))


def gated_deltanet(q: Any, k: Any, v: Any, alpha: Any, beta: Any) -> Any:
    """Differentiable Gated DeltaNet."""
    qr, kr, vr, ar, br = _to_raw(q), _to_raw(k), _to_raw(v), _to_raw(alpha), _to_raw(beta)
    res = _core.gated_deltanet(qr, kr, vr, ar, br)
    out = res[0] if isinstance(res, tuple) else res
    if not _should_track(q, k, v, alpha, beta):
        return out
    return custom_vjp(
        [q, k, v, alpha, beta],
        out,
        lambda go: list(_core.gated_deltanet_bwd(go, qr, kr, vr, ar, br)),
    )


def mamba2_ssd(x: Any, dt: Any, a: Any, b: Any, c: Any, d_skip: Any) -> Any:
    """Differentiable Mamba-2 Structured State Space Duality (SSD)."""
    xr, dtr, ar, br, cr, dr = _to_raw(x), _to_raw(dt), _to_raw(a), _to_raw(b), _to_raw(c), _to_raw(d_skip)
    res = _core.mamba2_ssd(xr, dtr, ar, br, cr, dr)
    out = res[0] if isinstance(res, tuple) else res
    if not _should_track(x, dt, a, b, c, d_skip):
        return out
    return custom_vjp(
        [x, dt, a, b, c, d_skip],
        out,
        lambda go: list(_core.mamba2_ssd_bwd(go, xr, dtr, ar, br, cr, dr)),
    )


def natten_2d(q: Any, k: Any, v: Any, kernel_size: int, scale: float) -> Any:
    """Differentiable 2D Neighborhood Attention (NATTEN)."""
    qr, kr, vr = _to_raw(q), _to_raw(k), _to_raw(v)
    out = _core.natten_2d(qr, kr, vr, kernel_size, scale)
    if not _should_track(q, k, v):
        return out
    return custom_vjp(
        [q, k, v],
        out,
        lambda go: list(_core.natten_2d_bwd(go, qr, kr, vr, out, kernel_size, scale)),
    )


def video_sta_3d(q: Any, k: Any, v: Any, wt: int, wh: int, ww: int, scale: float) -> Any:
    """Differentiable 3D Video Sliding Tile Attention (STA)."""
    qr, kr, vr = _to_raw(q), _to_raw(k), _to_raw(v)
    out = _core.video_sta_3d(qr, kr, vr, wt, wh, ww, scale)
    if not _should_track(q, k, v):
        return out
    return custom_vjp(
        [q, k, v],
        out,
        lambda go: list(_core.video_sta_3d_bwd(go, qr, kr, vr, out, wt, wh, ww, scale)),
    )


def flex_attention(
    q: Any,
    k: Any,
    v: Any,
    score_mod: str = "causal",
    window_size: int = 0,
    scale: float | None = None,
    softcap: float = 0.0,
    alibi_slopes: Any = None,
) -> Any:
    """Differentiable FlexAttention (Causal / Full / SlidingWindow / ALiBi / Softcap)."""
    qr, kr, vr = _to_raw(q), _to_raw(k), _to_raw(v)
    alr = _to_raw(alibi_slopes) if alibi_slopes is not None else None
    out = _core.flex_attention(qr, kr, vr, score_mod, window_size, scale, softcap, alr)
    if not _should_track(q, k, v):
        return out
    return custom_vjp(
        [q, k, v],
        out,
        lambda go: list(_core.flex_attention_bwd(go, qr, kr, vr, score_mod, window_size, scale, softcap, alr)),
    )


def moe_swiglu_ffn(
    x: Any,
    w_gate: Any,
    w_up: Any,
    w_down: Any,
    topk_weights: Any,
    topk_ids: Any,
) -> Any:
    """Differentiable MoE SwiGLU FFN (Top-K routed experts)."""
    xr, wg, wu, wd, tw, tids = (
        _to_raw(x),
        _to_raw(w_gate),
        _to_raw(w_up),
        _to_raw(w_down),
        _to_raw(topk_weights),
        _to_raw(topk_ids),
    )
    out = _core.moe_swiglu_ffn(xr, wg, wu, wd, tw, tids)
    if not _should_track(x, w_gate, w_up, w_down, topk_weights):
        return out
    return custom_vjp(
        [x, w_gate, w_up, w_down, topk_weights],
        out,
        lambda go: list(_core.moe_swiglu_ffn_bwd(go, xr, wg, wu, wd, tw, tids)),
    )


def mhc_sinkhorn_residual(streams: Any, h_raw: Any, sinkhorn_iters: int = 5) -> Any:
    """Differentiable DeepSeek-V4 mHC Sinkhorn-Knopp Doubly-Stochastic Residual Mixing."""
    sr, hr = _to_raw(streams), _to_raw(h_raw)
    out = _core.mhc_sinkhorn_residual(sr, hr, sinkhorn_iters)
    if not _should_track(streams, h_raw):
        return out
    return custom_vjp(
        [streams, h_raw],
        out,
        lambda go: list(_core.mhc_sinkhorn_residual_bwd(go, sr, hr, sinkhorn_iters)),
    )


def dino_koleo_loss(x: Any, eps: float = 1e-8) -> Any:
    """Differentiable DINOv2 / DINOv3 KoLeo Regularization Loss (returns 1-element Tensor tracked on Tape)."""
    import synop

    xr = _to_raw(x)
    if not _should_track(x):
        val = _core.dino_koleo_loss(xr, eps)
        return synop.Tensor.from_list([val], [1]).to(xr.device)
    val, dx = _core.dino_koleo_loss_bwd(xr, eps)
    out = synop.Tensor.from_list([val], [1]).to(xr.device)

    def _vjp(go):
        g_val = float(go.to("cpu").tolist()[0])
        return [dx * g_val]

    return custom_vjp([x], out, _vjp)


__all__ = [
    "adaln_zero",
    "mrope_3d",
    "roi_align_2d",
    "causal_conv3d",
    "patchify_3d",
    "conformer_conv_module",
    "ctc_loss",
    "gnn_segment_softmax",
    "fno2d_spectral_conv",
    "gla",
    "gated_deltanet",
    "mamba2_ssd",
    "natten_2d",
    "video_sta_3d",
    "flex_attention",
    "moe_swiglu_ffn",
    "mhc_sinkhorn_residual",
    "dino_koleo_loss",
]
