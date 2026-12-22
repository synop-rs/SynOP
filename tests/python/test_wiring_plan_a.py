"""End-to-end tests for Plan A cross-layer wiring:
- synop.dist hardware-aware DType compatibility guard & heterogeneous cluster negotiation
- synop.nn deformable attention, 3D video patchify/unpatchify/deconv, diffusion CFG/timestep, FAPE loss
- synop.framework DiagnosticsCallback & CallbackChain integration
"""

from __future__ import annotations

import json
import math

import pytest

import synop
from synop import dist, framework, nn


def test_dist_dtype_compatibility_guard_and_cluster_negotiation():
    volta = dist.RuntimeSystemProfile.from_cuda(7, 0, (12, 4), (2, 24))
    ampere = dist.RuntimeSystemProfile.from_cuda(8, 0, (12, 4), (2, 24))
    hopper = dist.RuntimeSystemProfile.from_cuda(9, 0, (12, 8), (2, 27))
    blackwell = dist.RuntimeSystemProfile.from_cuda(10, 0, (12, 8), (2, 27))

    # Volta lacks hardware BF16 -> falls back to F16 with GradScaler recommendation
    rep_volta = dist.resolve_dtype_rank(volta, "bf16", "auto_fallback")
    assert rep_volta.was_fallback is True
    assert rep_volta.resolved_compute == "f16"
    assert rep_volta.recommend_grad_scaler is True

    # Strict policy rejects unsupported FP8 on Ampere
    with pytest.raises(RuntimeError):
        dist.resolve_dtype_rank(ampere, "f8e4m3", "strict_error")

    # Heterogeneous H100 + A100 cluster downgrades FP8 -> BF16 with bottleneck_rank == 1
    rep_cluster = dist.negotiate_cluster_dtype([hopper, ampere], "f8e4m3", "auto_fallback")
    assert rep_cluster.was_fallback is True
    assert rep_cluster.resolved_compute == "bf16"
    assert rep_cluster.resolved_collective_wire == "bf16"
    assert rep_cluster.bottleneck_rank == 1

    # NVFP4 native support on Blackwell CUDA 12.8 vs fallback on Hopper
    native_bw, _, _ = dist.resolve_nvfp4(blackwell, "auto_fallback")
    native_hp, fb_hp, _ = dist.resolve_nvfp4(hopper, "auto_fallback")
    assert native_bw is True
    assert native_hp is False
    assert fb_hp == "f8e4m3"


def test_nn_deformable_3d_video_diffusion_and_fape_wiring():
    # 1. MultiScaleDeformableAttention
    msda = nn.MultiScaleDeformableAttention(d_model=8, n_levels=2, n_heads=2, n_points=2, seed=7)
    q = synop.Tensor.ones([1, 3, 8])
    ref_pts = synop.Tensor.from_list([0.5] * (1 * 3 * 2 * 2), [1, 3, 2, 2])
    # Spatial shapes: (2, 2) + (1, 2) = 6 tokens
    val_flat = synop.Tensor.ones([1, 6, 8])
    out_msda = msda.forward(q, ref_pts, val_flat, [(2, 2), (1, 2)])
    assert out_msda.shape == [1, 3, 8]

    # 2. ConvTranspose3d
    deconv3d = nn.ConvTranspose3d(2, 4, kernel_size=(2, 2, 2), stride=(2, 2, 2), seed=11)
    vol = synop.Tensor.ones([1, 2, 2, 2, 2])
    up = deconv3d.forward(vol)
    assert up.shape == [1, 4, 4, 4, 4]

    # 3. PatchEmbed3d + Unpatchify3d round-trip shapes
    pe3d = nn.PatchEmbed3d(in_channels=3, d_model=16, patch_size=(2, 2, 2), seed=13)
    unp3d = nn.Unpatchify3d(d_model=16, out_channels=3, patch_size=(2, 2, 2), seed=17)
    vid = synop.Tensor.ones([1, 3, 4, 4, 4])
    tokens, coords = pe3d.forward(vid)
    assert tokens.shape == [1, 8, 16]
    assert len(coords) == 8
    recon = unp3d.forward(tokens, (2, 2, 2))
    assert recon.shape == [1, 3, 4, 4, 4]

    # 4. SinusoidalTimestepEmbed + cfg_combine
    temb = nn.SinusoidalTimestepEmbed(freq_dim=8, d_out=16, seed=19)
    t_out = temb.forward([0.0, 0.5, 1.0])
    assert t_out.shape == [3, 16]

    uncond = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2])
    cond = synop.Tensor.from_list([3.0, 4.0, 5.0, 6.0], [2, 2])
    guided = nn.cfg_combine(uncond, cond, 2.5)
    assert guided.tolist() == pytest.approx([6.0, 7.0, 8.0, 9.0], rel=1e-6)

    # 5. AlphaFold2 FAPE loss (identical frames/points -> ~0; shifted by 3.0 -> 0.3 for length_scale=10)
    eye = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
    zero_t = [0.0, 0.0, 0.0]
    pts = [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
    loss_zero = nn.fape_loss([eye], [zero_t], [eye], [zero_t], pts, pts, clamp_dist=10.0, length_scale=10.0, eps=0.0)
    assert loss_zero == pytest.approx(0.0, abs=1e-6)

    pts_shifted = [[4.0, 2.0, 3.0], [7.0, 5.0, 6.0]]
    loss_shift = nn.fape_loss([eye], [zero_t], [eye], [zero_t], pts_shifted, pts, clamp_dist=10.0, length_scale=10.0, eps=0.0)
    assert loss_shift == pytest.approx(0.3, rel=1e-5)


def test_framework_diagnostics_callback_wiring():
    cb = framework.DiagnosticsCallback(
        model_name="plan_a_model",
        every_n_steps=1,
        max_history=16,
        spike_z_threshold=4.0,
        stop_on_critical=True,
    )
    chain = framework.CallbackChain()
    chain.push_diagnostics(cb)

    # Healthy step continues
    act_ok = chain.emit_step_end(1, 0.5, {"grad_norm": 1.0})
    assert act_ok == "continue"
    assert cb.snapshot_count == 1
    snap = json.loads(cb.export_latest_json())
    assert snap["model_name"] == "plan_a_model"
    assert "<!DOCTYPE html>" in cb.export_latest_html()

    # Non-finite metric triggers critical stop_on_critical action
    act_stop = cb.on_step_end(2, {"loss": float("nan")})
    assert act_stop == "stop"
    assert cb.snapshot_count == 2
    assert "metric_non_finite" in cb.export_latest_markdown()
