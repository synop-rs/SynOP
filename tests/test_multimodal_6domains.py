"""Comprehensive Zero-NumPy end-to-end tests for Phase 4B-2:
6-domain multimodal, looped diffusion, ASR TDT, video sparse attention,
SageAttention, FAST DCT action codec, RTC stitching, MeanFlow, Shortcut/SCFM,
GRPO-Guard, Audio -WER reward, ReinFlow, and Flow Q-Learning (FQL).
"""

from __future__ import annotations

import math
import sys

import pytest

# Strictly enforce zero-NumPy execution before importing synop.
sys.modules["numpy"] = None  # type: ignore[assignment]

from synop import Tensor, compute, distill, nn, rl


def _det_values(count: int, seed: float = 0.0, scale: float = 0.6) -> list[float]:
    return [scale * math.sin(0.37 * (i + 1) + 1.19 * seed + 0.05 * (i % 11)) for i in range(count)]


# ---------------------------------------------------------------------------
# 1. Compute: Radial Spatiotemporal Attention
# ---------------------------------------------------------------------------


def test_radial_spatiotemporal_attn_dense_sparse_and_causal() -> None:
    b, h_q, h_kv, s_hw, d = 2, 4, 2, 12, 16
    q = Tensor.from_list(_det_values(b * h_q * s_hw * d, seed=1.0), [b, h_q, s_hw, d])
    k = Tensor.from_list(_det_values(b * h_kv * s_hw * d, seed=2.0), [b, h_kv, s_hw, d])
    v = Tensor.from_list(_det_values(b * h_kv * s_hw * d, seed=3.0), [b, h_kv, s_hw, d])

    # Single-frame full-band reduces identically to dense SDPA.
    out_dense, density_dense = compute.radial_spatiotemporal_attn(q, k, v, 1, s_hw, s_hw, causal_temporal=False)
    ref_sdpa, _ = compute.sdpa(q, k, v, is_causal=False)
    assert out_dense.shape == [b, h_q, s_hw, d]
    assert density_dense == pytest.approx(1.0, abs=1e-6)
    assert out_dense.tolist() == pytest.approx(ref_sdpa.tolist(), abs=1e-5)

    # Multi-frame 3D spatiotemporal sparsity & causal no-future-leakage invariant.
    frames, sp, d2 = 8, 16, 8
    n = frames * sp
    q2 = Tensor.from_list(_det_values(h_q * n * d2, seed=4.0), [1, h_q, n, d2])
    k2 = Tensor.from_list(_det_values(h_kv * n * d2, seed=5.0), [1, h_kv, n, d2])
    v2_vals = _det_values(h_kv * n * d2, seed=6.0)
    v2 = Tensor.from_list(v2_vals, [1, h_kv, n, d2])

    out_sparse, density_sparse = compute.radial_spatiotemporal_attn(q2, k2, v2, frames, sp, 8, causal_temporal=False)
    assert out_sparse.shape == [1, h_q, n, d2]
    assert 0.0 < density_sparse < 0.6
    assert all(math.isfinite(x) for x in out_sparse.tolist())

    out_ca, density_causal = compute.radial_spatiotemporal_attn(q2, k2, v2, frames, sp, 8, causal_temporal=True)
    assert 0.0 < density_causal < density_sparse

    v2_pert = list(v2_vals)
    for hi in range(h_kv):
        for t in range(1, frames):
            for s in range(sp):
                off = (hi * n + t * sp + s) * d2
                for m in range(d2):
                    v2_pert[off + m] += 100.0
    out_cb, _ = compute.radial_spatiotemporal_attn(
        q2, k2, Tensor.from_list(v2_pert, [1, h_kv, n, d2]), frames, sp, 8, causal_temporal=True
    )
    ca_list = out_ca.tolist()
    cb_list = out_cb.tolist()
    for hi in range(h_q):
        for s in range(sp):
            off = (hi * n + s) * d2
            assert ca_list[off : off + d2] == pytest.approx(cb_list[off : off + d2], abs=1e-6)

    with pytest.raises(ValueError):
        compute.radial_spatiotemporal_attn(q2, k2, v2, 0, sp, 4)
    with pytest.raises(ValueError):
        compute.radial_spatiotemporal_attn(q2, k2, v2, frames, sp + 1, 4)


# ---------------------------------------------------------------------------
# 2. Compute: SVG2 Semantic Block-Sparse Attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal", [False, True])
def test_svg2_semantic_block_sparse_attn_dense_match_and_sparse(causal: bool) -> None:
    b, h_q, h_kv, n, d = 2, 4, 2, 32, 16
    q = Tensor.from_list(_det_values(b * h_q * n * d, seed=11.0), [b, h_q, n, d])
    k = Tensor.from_list(_det_values(b * h_kv * n * d, seed=12.0), [b, h_kv, n, d])
    v = Tensor.from_list(_det_values(b * h_kv * n * d, seed=13.0), [b, h_kv, n, d])

    # Selecting all clusters matches dense SDPA identically.
    out_full, density_full = compute.svg2_semantic_block_sparse_attn(q, k, v, 8, 8, kmeans_iters=4, causal=causal)
    ref_sdpa, _ = compute.sdpa(q, k, v, is_causal=causal)
    assert out_full.shape == [b, h_q, n, d]
    assert out_full.tolist() == pytest.approx(ref_sdpa.tolist(), abs=1e-5)
    if not causal:
        assert density_full == pytest.approx(1.0, abs=1e-6)

    # Sparse top-2 cluster routing achieves strict sparsity with finite output.
    out_sparse, density_sparse = compute.svg2_semantic_block_sparse_attn(q, k, v, 8, 2, kmeans_iters=4, causal=causal)
    assert out_sparse.shape == [b, h_q, n, d]
    assert 0.0 < density_sparse < 0.75
    assert all(math.isfinite(x) for x in out_sparse.tolist())

    with pytest.raises(ValueError):
        compute.svg2_semantic_block_sparse_attn(q, k, v, 0, 1)
    with pytest.raises(ValueError):
        compute.svg2_semantic_block_sparse_attn(q, k, v, 4, 5)


# ---------------------------------------------------------------------------
# 3. Compute: SageAttention Smooth-Quant INT8 Attention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("causal", [False, True])
def test_sage_smooth_quant_attn_accuracy_and_outlier_invariance(causal: bool) -> None:
    b, h_q, h_kv, n, d = 1, 4, 2, 24, 16
    q = Tensor.from_list(_det_values(b * h_q * n * d, seed=21.0), [b, h_q, n, d])
    k_vals = _det_values(b * h_kv * n * d, seed=22.0)
    k = Tensor.from_list(k_vals, [b, h_kv, n, d])
    v = Tensor.from_list(_det_values(b * h_kv * n * d, seed=23.0), [b, h_kv, n, d])

    out_sage = compute.sage_smooth_quant_attn(q, k, v, block_size=8, causal=causal)
    ref_sdpa, _ = compute.sdpa(q, k, v, is_causal=causal)
    assert out_sage.shape == [b, h_q, n, d]
    assert out_sage.tolist() == pytest.approx(ref_sdpa.tolist(), abs=2e-2)

    # Channel-wise key smoothing absorbs massive constant channel outliers identically.
    k_outlier_vals = list(k_vals)
    for idx in range(0, len(k_outlier_vals), d):
        k_outlier_vals[idx] += 500.0
    out_outlier = compute.sage_smooth_quant_attn(
        q, Tensor.from_list(k_outlier_vals, [b, h_kv, n, d]), v, block_size=8, causal=causal
    )
    assert out_outlier.tolist() == pytest.approx(out_sage.tolist(), abs=1e-4)

    with pytest.raises(ValueError):
        compute.sage_smooth_quant_attn(q, k, v, block_size=0, causal=causal)


# ---------------------------------------------------------------------------
# 4 & 5. Compute: TDT Transducer Forward Loss & Greedy Decode
# ---------------------------------------------------------------------------


def test_tdt_transducer_forward_loss_and_validation() -> None:
    b, t_max, u_p1, vocab, d_dur = 2, 5, 3, 6, 3
    durations = [0, 1, 2]
    targets = [[1, 3], [2]]
    input_lengths = [5, 4]

    # Uniform logits -> finite positive loss
    tok_uniform = Tensor.from_list([0.0] * (b * t_max * u_p1 * vocab), [b, t_max, u_p1, vocab])
    dur_uniform = Tensor.from_list([0.0] * (b * t_max * u_p1 * d_dur), [b, t_max, u_p1, d_dur])
    loss_uniform = compute.tdt_transducer_forward_loss(
        tok_uniform, dur_uniform, targets, input_lengths, durations, blank_id=0
    )
    assert math.isfinite(loss_uniform) and loss_uniform > 0.0

    # Concentrated logits favoring the true alignment yield strictly smaller loss
    tok_sharp = [-6.0] * (b * t_max * u_p1 * vocab)
    dur_sharp = [-6.0] * (b * t_max * u_p1 * d_dur)

    def _set_tok(bi: int, t: int, u: int, sym: int) -> None:
        tok_sharp[(((bi * t_max + t) * u_p1 + u) * vocab) + sym] = 8.0

    def _set_dur(bi: int, t: int, u: int, d_idx: int) -> None:
        dur_sharp[(((bi * t_max + t) * u_p1 + u) * d_dur) + d_idx] = 8.0

    # Batch 0 (T=5, targets=[1, 3]): emit 1 (skip 2 -> t=2), emit 3 (skip 2 -> t=4), blank (skip 1 -> t=5)
    _set_tok(0, 0, 0, 1)
    _set_dur(0, 0, 0, 2)
    _set_tok(0, 2, 1, 3)
    _set_dur(0, 2, 1, 2)
    _set_tok(0, 4, 2, 0)
    _set_dur(0, 4, 2, 1)
    # Batch 1 (T=4, targets=[2]): emit 2 (skip 2 -> t=2), blank (skip 2 -> t=4)
    _set_tok(1, 0, 0, 2)
    _set_dur(1, 0, 0, 2)
    _set_tok(1, 2, 1, 0)
    _set_dur(1, 2, 1, 2)

    loss_sharp = compute.tdt_transducer_forward_loss(
        Tensor.from_list(tok_sharp, [b, t_max, u_p1, vocab]),
        Tensor.from_list(dur_sharp, [b, t_max, u_p1, d_dur]),
        targets,
        input_lengths,
        durations,
        blank_id=0,
    )
    assert math.isfinite(loss_sharp) and 0.0 <= loss_sharp < 0.05
    assert loss_sharp < loss_uniform

    with pytest.raises(ValueError):
        compute.tdt_transducer_forward_loss(tok_uniform, dur_uniform, [[0], [2]], input_lengths, durations, blank_id=0)
    with pytest.raises(ValueError):
        compute.tdt_transducer_forward_loss(tok_uniform, dur_uniform, targets, input_lengths, [0, 0, 0], blank_id=0)


def test_tdt_greedy_decode_frame_skipping_and_zero_dur_cap() -> None:
    t_len, vocab, d_dur = 6, 5, 3
    durations = [0, 1, 2]
    tok_vals = [-5.0] * (t_len * vocab)
    dur_vals = [-5.0] * (t_len * d_dur)

    # Frame 0: emit token 2, duration=2 (advances to frame 2 -> skips frame 1)
    tok_vals[0 * vocab + 2] = 5.0
    dur_vals[0 * d_dur + 2] = 5.0
    # Frame 1 (skipped): decoy token 4
    tok_vals[1 * vocab + 4] = 5.0
    dur_vals[1 * d_dur + 1] = 5.0
    # Frame 2: emit token 3, duration=1 (advances to frame 3)
    tok_vals[2 * vocab + 3] = 5.0
    dur_vals[2 * d_dur + 1] = 5.0
    # Frame 3: emit blank (0), duration=2 (advances to frame 5 -> skips frame 4)
    tok_vals[3 * vocab + 0] = 5.0
    dur_vals[3 * d_dur + 2] = 5.0
    # Frame 5: emit token 1, duration=1 (terminates at t=6)
    tok_vals[5 * vocab + 1] = 5.0
    dur_vals[5 * d_dur + 1] = 5.0

    tokens, timestamps, skipped = compute.tdt_greedy_decode(
        Tensor.from_list(tok_vals, [t_len, vocab]),
        Tensor.from_list(dur_vals, [t_len, d_dur]),
        durations,
        blank_id=0,
        max_symbols_per_step=4,
    )
    assert tokens == [2, 3, 1]
    assert timestamps == [0, 2, 5]
    assert skipped == 2

    # Zero-duration emission is safely capped by max_symbols_per_step.
    tok_z = [-5.0] * (2 * vocab)
    dur_z = [-5.0] * (2 * d_dur)
    for t in range(2):
        tok_z[t * vocab + 2] = 5.0
        dur_z[t * d_dur + 0] = 5.0
    tokens_z, ts_z, skipped_z = compute.tdt_greedy_decode(
        Tensor.from_list(tok_z, [2, vocab]),
        Tensor.from_list(dur_z, [2, d_dur]),
        durations,
        blank_id=0,
        max_symbols_per_step=3,
    )
    assert tokens_z == [2, 2, 2, 2, 2, 2]
    assert ts_z == [0, 0, 0, 1, 1, 1]
    assert skipped_z == 0

    with pytest.raises(ValueError):
        compute.tdt_greedy_decode(
            Tensor.from_list(tok_vals, [t_len, vocab]),
            Tensor.from_list(dur_vals, [t_len, d_dur]),
            durations,
            blank_id=0,
            max_symbols_per_step=0,
        )


# ---------------------------------------------------------------------------
# 6 & 7. Compute: FAST DCT Action Encode & Decode
# ---------------------------------------------------------------------------


def test_fast_dct_action_codec_exact_and_quantized_roundtrip() -> None:
    b, horizon, action_dim = 2, 16, 7
    act_vals = _det_values(b * horizon * action_dim, seed=31.0, scale=1.5)
    actions = Tensor.from_list(act_vals, [b, horizon, action_dim])

    tokens_lo, coeffs = compute.fast_dct_action_encode(actions, scale=10.0)
    tokens_hi, _ = compute.fast_dct_action_encode(actions, scale=200.0)
    assert tokens_lo.shape == [b, horizon, action_dim]
    assert coeffs.shape == [b, horizon, action_dim]

    # Parseval energy preservation of orthonormal Type-II DCT.
    e_in = sum(x * x for x in act_vals)
    e_dct = sum(c * c for c in coeffs.tolist())
    assert e_dct == pytest.approx(e_in, rel=1e-5)

    # Exact continuous round-trip with F32 coeffs and scale=1.0.
    recon_exact = compute.fast_dct_action_decode(coeffs, scale=1.0)
    assert recon_exact.shape == [b, horizon, action_dim]
    assert recon_exact.tolist() == pytest.approx(act_vals, abs=1e-5)

    # Quantized I32 round-trip accuracy improves monotonically with scale.
    recon_lo = compute.fast_dct_action_decode(tokens_lo, scale=10.0)
    recon_hi = compute.fast_dct_action_decode(tokens_hi, scale=200.0)
    err_lo = max(abs(a - b_) for a, b_ in zip(act_vals, recon_lo.tolist()))
    err_hi = max(abs(a - b_) for a, b_ in zip(act_vals, recon_hi.tolist()))
    assert err_hi < 0.02
    assert err_hi < err_lo

    with pytest.raises(ValueError):
        compute.fast_dct_action_encode(actions, scale=0.0)
    with pytest.raises(ValueError):
        compute.fast_dct_action_decode(tokens_lo, scale=-1.0)


# ---------------------------------------------------------------------------
# 8 & 9. NN: Looped Diffusion & Robotics Stitching (RTC + Latent Cycle Shift)
# ---------------------------------------------------------------------------


def test_rtc_blend_prefix_inpaint_bit_exact_prefix_and_smooth_transition() -> None:
    horizon, action_dim = 10, 3
    committed_prefix_len, delay_steps = 3, 4
    prev_chunk = [float(t) + 0.25 * a for t in range(horizon) for a in range(action_dim)]
    proposed_chunk = [100.0 + float(t) + 0.25 * a for t in range(horizon) for a in range(action_dim)]

    stitched = nn.rtc_blend_prefix_inpaint(
        prev_chunk,
        proposed_chunk,
        horizon,
        action_dim,
        committed_prefix_len,
        delay_steps,
        soft_mask_decay=2.0,
    )
    assert len(stitched) == horizon * action_dim

    # Hard committed prefix [0..3) preserved bit-identically.
    assert stitched[: committed_prefix_len * action_dim] == prev_chunk[: committed_prefix_len * action_dim]
    # Fresh suffix [7..10) copied bit-identically.
    suffix_start = (committed_prefix_len + delay_steps) * action_dim
    assert stitched[suffix_start:] == proposed_chunk[suffix_start:]

    # Transition region [3..7) monotonically blends from prev toward proposed.
    ratios = []
    for t in range(committed_prefix_len, committed_prefix_len + delay_steps):
        idx = t * action_dim
        r = (stitched[idx] - prev_chunk[idx]) / (proposed_chunk[idx] - prev_chunk[idx])
        assert 0.0 < r < 1.0
        ratios.append(r)
    assert ratios == sorted(ratios) and ratios[0] < ratios[-1]

    with pytest.raises(ValueError):
        nn.rtc_blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, horizon + 1, 2)
    with pytest.raises(ValueError):
        nn.rtc_blend_prefix_inpaint(prev_chunk, proposed_chunk, horizon, action_dim, 2, 2, soft_mask_decay=0.0)


def test_latent_cycle_shift_frames_bit_exact_roundtrip() -> None:
    b, f, s, d = 2, 6, 4, 3
    vals = [float(i) * 0.25 - 10.0 for i in range(b * f * s * d)]
    latent = Tensor.from_list(vals, [b, f, s, d])

    shifted = nn.latent_cycle_shift_frames(latent, 2)
    assert shifted.shape == [b, f, s, d]
    shifted_vals = shifted.tolist()
    for bi in range(b):
        for fi in range(f):
            src_f = (fi + 2) % f
            for si in range(s):
                for di in range(d):
                    dst_idx = ((bi * f + fi) * s + si) * d + di
                    src_idx = ((bi * f + src_f) * s + si) * d + di
                    assert shifted_vals[dst_idx] == vals[src_idx]

    # Exact bit-for-bit inverse via inverse=True.
    restored = nn.latent_cycle_shift_frames(shifted, 2, inverse=True)
    assert restored.tolist() == vals

    # Full-cycle shift returns bit-identical tensor.
    full_cycle = nn.latent_cycle_shift_frames(latent, f)
    assert full_cycle.tolist() == vals

    with pytest.raises(ValueError):
        nn.latent_cycle_shift_frames(Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2]), 1)


# ---------------------------------------------------------------------------
# 10 & 11. Distill: MeanFlow & Shortcut/SCFM
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive_p", [0.0, 0.5, 1.0])
def test_mean_flow_step_finite_difference_and_clipping(adaptive_p: float) -> None:
    u_pred = [0.4, -0.7, 1.1, 0.25]
    v_t = [0.9, -0.2, 0.5, -0.4]
    jvp = [0.3, -0.6, 0.8, 0.2]
    r, t, c = 0.2, 0.8, 1e-2

    out = distill.mean_flow_step(u_pred, v_t, jvp, r, t, adaptive_p=adaptive_p, adaptive_c=c)
    assert out["r"] == pytest.approx(r)
    assert out["t"] == pytest.approx(t)
    assert out["interval_span"] == pytest.approx(t - r)
    expected_u_tgt = [vt - (t - r) * dv for vt, dv in zip(v_t, jvp)]
    assert out["u_target"] == pytest.approx(expected_u_tgt, abs=1e-12)
    assert out["one_step_nfe_residual"] == pytest.approx(math.sqrt(out["mse_loss"]), abs=1e-12)

    # Central finite-difference check of d_u_pred against effective_potential_loss.
    eps = 1e-6
    for i in range(len(u_pred)):
        up = list(u_pred)
        um = list(u_pred)
        up[i] += eps
        um[i] -= eps
        p_plus = distill.mean_flow_step(up, v_t, jvp, r, t, adaptive_p=adaptive_p, adaptive_c=c)[
            "effective_potential_loss"
        ]
        p_minus = distill.mean_flow_step(um, v_t, jvp, r, t, adaptive_p=adaptive_p, adaptive_c=c)[
            "effective_potential_loss"
        ]
        fd = (p_plus - p_minus) / (2.0 * eps)
        assert out["d_u_pred"][i] == pytest.approx(fd, abs=1e-5)

    # JVP norm clipping scales oversized tangents cleanly.
    clipped_out = distill.mean_flow_step(u_pred, v_t, [30.0, 40.0, 0.0, 0.0], 0.0, 1.0, jvp_clip_norm=5.0)
    assert clipped_out["u_target"][0] == pytest.approx(v_t[0] - 3.0, abs=1e-12)
    assert clipped_out["u_target"][1] == pytest.approx(v_t[1] - 4.0, abs=1e-12)

    with pytest.raises(ValueError):
        distill.mean_flow_step(u_pred, v_t, jvp, 0.8, 0.2)


def test_shortcut_scfm_step_finite_difference_and_validation() -> None:
    s_2d = [0.6, -0.3, 0.9, -0.5]
    s_1 = [0.2, -0.4, 0.7, -0.1]
    s_2 = [0.8, 0.0, 0.5, -0.7]
    s_base = [0.1, -0.2, 0.3, 0.4]
    v_true = [0.5, -0.1, -0.2, 0.6]
    s_cum = [0.55, -0.25, 0.65, -0.35]
    t, d = 0.25, 0.25

    out = distill.shortcut_scfm_step(
        s_2d,
        s_1,
        s_2,
        t,
        d,
        fm_anchor=(s_base, v_true),
        cumulative_target=s_cum,
        sc_weight=1.0,
        fm_weight=0.4,
        cumulative_weight=0.3,
    )
    assert out["s_target"] == pytest.approx([0.5 * (a + b_) for a, b_ in zip(s_1, s_2)], abs=1e-12)
    assert out["total_loss"] == pytest.approx(
        1.0 * out["sc_loss"] + 0.4 * out["fm_loss"] + 0.3 * out["cumulative_loss"], abs=1e-12
    )
    assert out["d_s_base"] is not None

    # Central finite-difference check for d_s_2d and d_s_base.
    eps = 1e-6
    for i in range(len(s_2d)):
        p = list(s_2d)
        m = list(s_2d)
        p[i] += eps
        m[i] -= eps
        lp = distill.shortcut_scfm_step(
            p, s_1, s_2, t, d, fm_anchor=(s_base, v_true), cumulative_target=s_cum, sc_weight=1.0, fm_weight=0.4, cumulative_weight=0.3
        )["total_loss"]
        lm = distill.shortcut_scfm_step(
            m, s_1, s_2, t, d, fm_anchor=(s_base, v_true), cumulative_target=s_cum, sc_weight=1.0, fm_weight=0.4, cumulative_weight=0.3
        )["total_loss"]
        assert out["d_s_2d"][i] == pytest.approx((lp - lm) / (2.0 * eps), abs=1e-5)

        bp = list(s_base)
        bm = list(s_base)
        bp[i] += eps
        bm[i] -= eps
        blp = distill.shortcut_scfm_step(
            s_2d, s_1, s_2, t, d, fm_anchor=(bp, v_true), cumulative_target=s_cum, sc_weight=1.0, fm_weight=0.4, cumulative_weight=0.3
        )["total_loss"]
        blm = distill.shortcut_scfm_step(
            s_2d, s_1, s_2, t, d, fm_anchor=(bm, v_true), cumulative_target=s_cum, sc_weight=1.0, fm_weight=0.4, cumulative_weight=0.3
        )["total_loss"]
        assert out["d_s_base"][i] == pytest.approx((blp - blm) / (2.0 * eps), abs=1e-5)

    # Without fm_anchor -> d_s_base is None and fm_loss is 0.
    no_anchor = distill.shortcut_scfm_step(s_2d, s_1, s_2, t, d)
    assert no_anchor["d_s_base"] is None
    assert no_anchor["fm_loss"] == 0.0

    with pytest.raises(ValueError):
        distill.shortcut_scfm_step(s_2d, s_1, s_2, 0.7, 0.25)


# ---------------------------------------------------------------------------
# 12 & 13. RL: GRPO-Guard Regulated Ratio & Audio Negative WER Reward
# ---------------------------------------------------------------------------


def test_grpo_guard_regulated_ratio_variance_regulation_and_bounds() -> None:
    noisy_deltas = [-2.5, -0.8, 0.3, 1.9, 3.1]
    out = rl.grpo_guard_regulated_ratio(
        noisy_deltas,
        target_std=0.2,
        eps_low=0.2,
        eps_high=0.28,
        center_log_ratios=True,
    )
    assert out["normalization_scale"] > 5.0
    assert sum(out["normalized_log_ratios"]) / len(noisy_deltas) == pytest.approx(0.0, abs=1e-10)
    for reg in out["regulated_ratios"]:
        assert 0.8 - 1e-12 <= reg <= 1.28 + 1e-12
    assert 0.0 <= out["clip_fraction"] <= 1.0

    # Low-variance group: default does not amplify (scale == 1.0), always_normalize rescales.
    calm_deltas = [-0.02, 0.0, 0.02]
    calm_default = rl.grpo_guard_regulated_ratio(calm_deltas, target_std=0.2, always_normalize=False)
    calm_always = rl.grpo_guard_regulated_ratio(calm_deltas, target_std=0.2, always_normalize=True)
    assert calm_default["normalization_scale"] == pytest.approx(1.0, abs=1e-12)
    assert calm_always["normalization_scale"] < 0.2

    with pytest.raises(ValueError):
        rl.grpo_guard_regulated_ratio([])
    with pytest.raises(ValueError):
        rl.grpo_guard_regulated_ratio(calm_deltas, eps_low=1.0)


def test_negative_wer_reward_exact_levenshtein() -> None:
    assert rl.negative_wer_reward(["the", "cat", "sat"], ["the", "cat", "sat"]) == 0.0
    assert rl.negative_wer_reward("the cat sat", "the cat sat") == 0.0
    assert rl.negative_wer_reward(["the", "cat", "sat"], ["the", "dog", "sat"]) == pytest.approx(-1.0 / 3.0)
    assert rl.negative_wer_reward("the cat sat on mat", "the cat mat") == pytest.approx(-2.0 / 5.0)
    assert rl.negative_wer_reward([], []) == 0.0
    assert rl.negative_wer_reward([], ["extra", "words"]) == -2.0
    assert rl.negative_wer_reward(["hello", "world"], []) == -1.0


# ---------------------------------------------------------------------------
# 14 & 15. RL: ReinFlow & Flow Q-Learning (FQL)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kl_kind", ["k1", "k2", "k3"])
def test_reinflow_step_loss_finite_difference_and_clipping(kl_kind: str) -> None:
    mu = [[0.2, -0.4, 0.5], [-0.1, 0.3, -0.2]]
    log_sigma = [[-0.5, -0.3, -0.7], [-0.4, -0.6, -0.2]]
    next_actions = [[0.35, -0.25, 0.4], [0.05, 0.2, -0.1]]

    # First evaluate to obtain exact on-policy log-prob, then perturb slightly for unclipped ratio.
    probe = rl.reinflow_step_loss(mu, log_sigma, next_actions, old_log_prob=0.0, advantage=0.0)
    old_lp = probe["total_log_prob"] - 0.05
    ref_lp = probe["total_log_prob"] + 0.08
    adv = 1.35

    out = rl.reinflow_step_loss(
        mu,
        log_sigma,
        next_actions,
        old_lp,
        adv,
        ref_log_prob=ref_lp,
        clip_low=0.25,
        clip_high=0.25,
        entropy_coef=0.03,
        kl_beta=0.05,
        kl_kind=kl_kind,
    )
    assert out["clipped"] is False
    assert len(out["per_step_log_probs"]) == 2
    assert sum(out["per_step_log_probs"]) == pytest.approx(out["total_log_prob"], abs=1e-12)
    assert out["total_loss"] == pytest.approx(
        out["policy_loss"] - 0.03 * out["entropy"] + 0.05 * out["kl_loss"], abs=1e-12
    )

    eps = 1e-6
    for k in range(len(mu)):
        for d_idx in range(len(mu[k])):
            mu_p = [list(row) for row in mu]
            mu_m = [list(row) for row in mu]
            mu_p[k][d_idx] += eps
            mu_m[k][d_idx] -= eps
            lp = rl.reinflow_step_loss(
                mu_p, log_sigma, next_actions, old_lp, adv, ref_log_prob=ref_lp, clip_low=0.25, clip_high=0.25, entropy_coef=0.03, kl_beta=0.05, kl_kind=kl_kind
            )["total_loss"]
            lm = rl.reinflow_step_loss(
                mu_m, log_sigma, next_actions, old_lp, adv, ref_log_prob=ref_lp, clip_low=0.25, clip_high=0.25, entropy_coef=0.03, kl_beta=0.05, kl_kind=kl_kind
            )["total_loss"]
            assert out["d_mu"][k][d_idx] == pytest.approx((lp - lm) / (2.0 * eps), abs=1e-5)

            ls_p = [list(row) for row in log_sigma]
            ls_m = [list(row) for row in log_sigma]
            ls_p[k][d_idx] += eps
            ls_m[k][d_idx] -= eps
            sp = rl.reinflow_step_loss(
                mu, ls_p, next_actions, old_lp, adv, ref_log_prob=ref_lp, clip_low=0.25, clip_high=0.25, entropy_coef=0.03, kl_beta=0.05, kl_kind=kl_kind
            )["total_loss"]
            sm = rl.reinflow_step_loss(
                mu, ls_m, next_actions, old_lp, adv, ref_log_prob=ref_lp, clip_low=0.25, clip_high=0.25, entropy_coef=0.03, kl_beta=0.05, kl_kind=kl_kind
            )["total_loss"]
            assert out["d_log_sigma"][k][d_idx] == pytest.approx((sp - sm) / (2.0 * eps), abs=1e-5)

    with pytest.raises(ValueError):
        rl.reinflow_step_loss(mu, [[-25.0, 0.0, 0.0], [0.0, 0.0, 0.0]], next_actions, old_lp, adv)


def test_fql_step_three_term_losses_and_exact_gradients() -> None:
    v_pred = [0.7, -0.4, 0.9, 0.1]
    a0_noise = [-0.2, 0.5, -0.3, 0.4]
    a1_data = [0.6, 0.1, 0.8, 0.2]
    q_pred = 2.4
    reward = 1.5
    next_target_q = 3.0
    a_1step = [0.55, 0.05, 0.72, 0.25]
    a_flow_sg = [0.60, 0.10, 0.80, 0.20]
    q_1step = 2.9
    d_q_da = [0.4, -0.3, 0.8, -0.2]

    out = rl.fql_step(
        v_pred,
        a0_noise,
        a1_data,
        q_pred,
        reward,
        False,
        next_target_q,
        a_1step,
        a_flow_sg,
        q_1step,
        d_q_da,
        gamma=0.95,
        alpha_distill=8.0,
        bc_weight=1.2,
        critic_weight=0.8,
        actor_weight=0.5,
    )
    assert out["td_target"] == pytest.approx(reward + 0.95 * next_target_q, abs=1e-12)
    assert out["td_error"] == pytest.approx(q_pred - out["td_target"], abs=1e-12)
    assert out["critic_loss"] == pytest.approx(out["td_error"] ** 2, abs=1e-12)
    assert out["actor_loss"] == pytest.approx(-q_1step + 8.0 * out["distill_mse"], abs=1e-12)
    assert out["total_loss"] == pytest.approx(
        1.2 * out["bc_loss"] + 0.8 * out["critic_loss"] + 0.5 * out["actor_loss"], abs=1e-12
    )

    # Terminal transition (`done=True`) zeros bootstrap term.
    out_done = rl.fql_step(
        v_pred, a0_noise, a1_data, q_pred, reward, True, next_target_q, a_1step, a_flow_sg, q_1step, d_q_da, gamma=0.95
    )
    assert out_done["td_target"] == pytest.approx(reward, abs=1e-12)

    # Central finite-difference check for d_v_pred, d_q_pred, and d_a_1step.
    eps = 1e-6
    for i in range(len(v_pred)):
        vp = list(v_pred)
        vm = list(v_pred)
        vp[i] += eps
        vm[i] -= eps
        lp = rl.fql_step(
            vp, a0_noise, a1_data, q_pred, reward, False, next_target_q, a_1step, a_flow_sg, q_1step, d_q_da,
            gamma=0.95, alpha_distill=8.0, bc_weight=1.2, critic_weight=0.8, actor_weight=0.5
        )["total_loss"]
        lm = rl.fql_step(
            vm, a0_noise, a1_data, q_pred, reward, False, next_target_q, a_1step, a_flow_sg, q_1step, d_q_da,
            gamma=0.95, alpha_distill=8.0, bc_weight=1.2, critic_weight=0.8, actor_weight=0.5
        )["total_loss"]
        assert out["d_v_pred"][i] == pytest.approx((lp - lm) / (2.0 * eps), abs=1e-5)

        # For a_1step, linearize q_1step(a_1step + eps*e_i) = q_1step + eps * d_q_da[i].
        ap = list(a_1step)
        am = list(a_1step)
        ap[i] += eps
        am[i] -= eps
        alp = rl.fql_step(
            v_pred, a0_noise, a1_data, q_pred, reward, False, next_target_q, ap, a_flow_sg, q_1step + eps * d_q_da[i], d_q_da,
            gamma=0.95, alpha_distill=8.0, bc_weight=1.2, critic_weight=0.8, actor_weight=0.5
        )["total_loss"]
        alm = rl.fql_step(
            v_pred, a0_noise, a1_data, q_pred, reward, False, next_target_q, am, a_flow_sg, q_1step - eps * d_q_da[i], d_q_da,
            gamma=0.95, alpha_distill=8.0, bc_weight=1.2, critic_weight=0.8, actor_weight=0.5
        )["total_loss"]
        assert out["d_a_1step"][i] == pytest.approx((alp - alm) / (2.0 * eps), abs=1e-5)

    qp = rl.fql_step(
        v_pred, a0_noise, a1_data, q_pred + eps, reward, False, next_target_q, a_1step, a_flow_sg, q_1step, d_q_da,
        gamma=0.95, alpha_distill=8.0, bc_weight=1.2, critic_weight=0.8, actor_weight=0.5
    )["total_loss"]
    qm = rl.fql_step(
        v_pred, a0_noise, a1_data, q_pred - eps, reward, False, next_target_q, a_1step, a_flow_sg, q_1step, d_q_da,
        gamma=0.95, alpha_distill=8.0, bc_weight=1.2, critic_weight=0.8, actor_weight=0.5
    )["total_loss"]
    assert out["d_q_pred"] == pytest.approx((qp - qm) / (2.0 * eps), abs=1e-5)

    with pytest.raises(ValueError):
        rl.fql_step(v_pred, a0_noise, a1_data, q_pred, reward, False, next_target_q, a_1step, a_flow_sg, q_1step, d_q_da, gamma=1.5)


# ---------------------------------------------------------------------------
# Module Surface Separation & Zero-NumPy Verification
# ---------------------------------------------------------------------------


def test_module_boundaries_and_zero_numpy_runtime() -> None:
    # Non-RL distillation primitives live strictly in synop.distill, never in synop.rl.
    assert hasattr(distill, "mean_flow_step")
    assert hasattr(distill, "shortcut_scfm_step")
    assert not hasattr(rl, "mean_flow_step")
    assert not hasattr(rl, "shortcut_scfm_step")

    # Pure RL primitives live in synop.rl.
    for name in ("grpo_guard_regulated_ratio", "negative_wer_reward", "reinflow_step_loss", "fql_step"):
        assert hasattr(rl, name)

    # Zero-NumPy runtime guarantee held throughout the entire test module.
    assert sys.modules.get("numpy") is None
