"""End-to-end live tests for newly exposed L1 Quant/FP8/Fused, L5 Calibrated Decision/Escalation,
and L6 RLCD/Masked Surrogate Python APIs (zero-NumPy pure SynOP).
"""

from __future__ import annotations

import math

import pytest

from synop import Tensor, compute, rl, serve


# ---------------------------------------------------------------------------
# Layer 1: FP8 Scaled Linear, Fused Micro-Ops, GGUF & Group-INT4
# ---------------------------------------------------------------------------


def _make_deterministic_matrix(rows: int, cols: int, scale: float = 0.25) -> Tensor:
    vals = [
        scale * math.sin(0.37 * (r * cols + c) + 0.11 * r - 0.07 * c)
        for r in range(rows)
        for c in range(cols)
    ]
    return Tensor.from_list(vals, [rows, cols])


def test_l1_fp8_quantize_and_scaled_linear() -> None:
    m, k, n = 4, 32, 16
    x = _make_deterministic_matrix(m, k, scale=0.8)
    w = _make_deterministic_matrix(n, k, scale=0.6)
    bias = Tensor.from_list([0.05 * (i - 7) for i in range(n)], [n])

    ref_no_bias = compute.matmul(x, w, transpose_b=True).tolist()
    ref_with_bias = [
        ref_no_bias[r * n + c] + bias.tolist()[c] for r in range(m) for c in range(n)
    ]

    # E4M3FN per-channel with bias
    w_fp8_pc, scale_pc = compute.quantize_fp8_e4m3(w, per_channel=True)
    assert w_fp8_pc.shape == [n, k]
    assert scale_pc.shape == [n]
    y_pc = compute.fp8_scaled_linear(x, w_fp8_pc, scale_pc, is_e5m2=False, bias=bias)
    assert y_pc.shape == [m, n]
    assert y_pc.tolist() == pytest.approx(ref_with_bias, abs=0.15, rel=0.15)

    # E4M3FN per-tensor without bias
    w_fp8_pt, scale_pt = compute.quantize_fp8_e4m3(w, per_channel=False)
    assert w_fp8_pt.shape == [n, k]
    assert scale_pt.shape == [1]
    y_pt = compute.fp8_scaled_linear(x, w_fp8_pt, scale_pt, is_e5m2=False, bias=None)
    assert y_pt.shape == [m, n]
    assert y_pt.tolist() == pytest.approx(ref_no_bias, abs=0.20, rel=0.20)

    # E5M2 path
    w_e5m2, scale_e5m2 = compute.quantize_fp8_e5m2(w, per_channel=True)
    assert w_e5m2.shape == [n, k]
    y_e5m2 = compute.fp8_scaled_linear(x, w_e5m2, scale_e5m2, is_e5m2=True, bias=bias)
    assert y_e5m2.shape == [m, n]
    assert y_e5m2.tolist() == pytest.approx(ref_with_bias, abs=0.25, rel=0.25)


def test_l1_fused_residual_rmsnorm_and_silu_mul() -> None:
    residual = Tensor.from_list([1.0, -2.0, 0.5, 3.0, -1.5, 2.5, 0.25, -0.75], [2, 4])
    delta = Tensor.from_list([0.2, 0.4, -0.5, 0.1, 0.5, -0.5, 0.75, 0.25], [2, 4])
    weight = Tensor.from_list([1.0, 1.2, 0.8, 1.5], [4])
    eps = 1e-5

    new_res, normed = compute.fused_residual_rmsnorm(residual, delta, weight, eps=eps)
    expected_res = compute.add(residual, delta)
    expected_normed = compute.rmsnorm(expected_res, weight, eps=eps)

    assert new_res.shape == [2, 4]
    assert normed.shape == [2, 4]
    assert new_res.tolist() == pytest.approx(expected_res.tolist(), abs=1e-5)
    assert normed.tolist() == pytest.approx(expected_normed.tolist(), abs=1e-5)

    # Fused SiLU-Mul
    gate = Tensor.from_list([-2.0, -0.5, 0.0, 0.5, 1.5, 3.0], [2, 3])
    up = Tensor.from_list([0.4, -1.2, 2.0, 0.7, -0.3, 1.1], [2, 3])
    fused = compute.fused_silu_mul(gate, up)
    expected_silu_mul = [
        (g / (1.0 + math.exp(-g))) * u for g, u in zip(gate.tolist(), up.tolist())
    ]
    assert fused.shape == [2, 3]
    assert fused.tolist() == pytest.approx(expected_silu_mul, abs=1e-5)


def test_l1_gguf_pack_and_quantized_linear() -> None:
    # Q8_0 (block_elems = 32, block_bytes = 34)
    m, k_q8, n = 3, 64, 8
    x_q8 = _make_deterministic_matrix(m, k_q8, scale=0.5)
    w_q8 = _make_deterministic_matrix(n, k_q8, scale=0.5)
    bias = Tensor.from_list([0.1 * i for i in range(n)], [n])
    raw_q8 = compute.pack_gguf_q8_0(w_q8)
    assert raw_q8.shape == [n, (k_q8 // 32) * 34]

    ref_q8 = compute.matmul(x_q8, w_q8, transpose_b=True).tolist()
    ref_q8_b = [ref_q8[r * n + c] + bias.tolist()[c] for r in range(m) for c in range(n)]
    y_q8 = compute.quantized_linear_gguf(x_q8, raw_q8, n, k_q8, scheme="q8_0", bias=bias)
    assert y_q8.shape == [m, n]
    assert y_q8.tolist() == pytest.approx(ref_q8_b, abs=0.05)

    # Q4_K (block_elems = 256, block_bytes = 144)
    k_q4k = 256
    x_q4k = _make_deterministic_matrix(m, k_q4k, scale=0.3)
    w_q4k = _make_deterministic_matrix(n, k_q4k, scale=0.3)
    raw_q4k = compute.pack_gguf_q4_k(w_q4k)
    assert raw_q4k.shape == [n, (k_q4k // 256) * 144]

    ref_q4k = compute.matmul(x_q4k, w_q4k, transpose_b=True).tolist()
    y_q4k = compute.quantized_linear_gguf(x_q4k, raw_q4k, n, k_q4k, scheme="q4_k", bias=None)
    assert y_q4k.shape == [m, n]
    assert y_q4k.tolist() == pytest.approx(ref_q4k, abs=0.25)

    with pytest.raises(ValueError):
        compute.quantized_linear_gguf(x_q4k, raw_q4k, n, k_q4k, scheme="unknown_gguf")


def test_l1_group_int4_pack_and_quantized_linear() -> None:
    m, k, n = 3, 128, 8
    x = _make_deterministic_matrix(m, k, scale=0.4)
    w = _make_deterministic_matrix(n, k, scale=0.4)
    bias = Tensor.from_list([-0.2 + 0.05 * i for i in range(n)], [n])
    ref = compute.matmul(x, w, transpose_b=True).tolist()
    ref_b = [ref[r * n + c] + bias.tolist()[c] for r in range(m) for c in range(n)]

    # Asymmetric Group-INT4 (group_size=32)
    qw_asym, sc_asym, qz_asym = compute.pack_group_int4_weights(w, group_size=32, symmetric=False)
    assert qw_asym.shape == [n, k // 8]
    assert sc_asym.shape == [n, k // 32]
    assert qz_asym is not None
    y_asym = compute.quantized_linear_group_int4(
        x, qw_asym, sc_asym, group_size=32, qzeros=qz_asym, bias=bias
    )
    assert y_asym.shape == [m, n]
    assert y_asym.tolist() == pytest.approx(ref_b, abs=0.20)

    # Symmetric Group-INT4 (group_size=128)
    qw_sym, sc_sym, qz_sym = compute.pack_group_int4_weights(w, group_size=128, symmetric=True)
    assert qw_sym.shape == [n, k // 8]
    assert sc_sym.shape == [n, k // 128]
    assert qz_sym is None
    y_sym = compute.quantized_linear_group_int4(
        x, qw_sym, sc_sym, group_size=128, qzeros=None, bias=None
    )
    assert y_sym.shape == [m, n]
    assert y_sym.tolist() == pytest.approx(ref, abs=0.25)


# ---------------------------------------------------------------------------
# Layer 5: Calibrated Decision Scoring, Calibration Metrics & Escalation Gate
# ---------------------------------------------------------------------------


def test_l5_score_decision_candidates_choice_and_ordinal() -> None:
    raw = [2.5, 0.5, -1.0]
    res_t1 = serve.score_decision_candidates(raw, temperature=1.0)
    assert res_t1["kind"] == "choice"
    assert res_t1["best_index"] == 0
    assert sum(res_t1["probabilities"]) == pytest.approx(1.0, abs=1e-12)
    assert res_t1["confidence"] == pytest.approx(res_t1["probabilities"][0], abs=1e-12)
    assert res_t1["margin"] == pytest.approx(
        res_t1["probabilities"][0] - res_t1["probabilities"][1], abs=1e-12
    )
    assert 0.0 <= res_t1["normalized_entropy"] <= 1.0

    # Higher temperature flattens distribution while keeping argmax
    res_t2 = serve.score_decision_candidates(raw, temperature=2.5)
    assert res_t2["best_index"] == 0
    assert res_t2["confidence"] < res_t1["confidence"]
    assert res_t2["entropy"] > res_t1["entropy"]

    # Ordinal rubric scoring
    levels = [1.0, 2.0, 3.0, 4.0]
    ord_res = serve.score_decision_candidates(
        [-2.0, 0.0, 2.0, 1.0], temperature=1.0, ordinal_levels=levels
    )
    assert ord_res["kind"] == "ordinal_score"
    assert ord_res["best_index"] == 2
    assert ord_res["best_level"] == pytest.approx(3.0)
    expected = sum(l * p for l, p in zip(levels, ord_res["probabilities"]))
    assert ord_res["expected_score"] == pytest.approx(expected, abs=1e-12)
    assert ord_res["score_variance"] >= 0.0
    assert ord_res["score_std"] == pytest.approx(math.sqrt(ord_res["score_variance"]), abs=1e-12)


def test_l5_calibration_metrics_and_newton_temperature_scaling() -> None:
    # Perfectly calibrated 2-class batch: 2 samples at 0.5 confidence, 1 right and 1 wrong
    probs_perfect = [[0.5, 0.5], [0.5, 0.5]]
    targets_perfect = [0, 1]
    cal_perf = serve.compute_calibration_metrics(probs_perfect, targets_perfect, num_bins=10)
    assert cal_perf["accuracy"] == pytest.approx(0.5)
    assert cal_perf["mean_confidence"] == pytest.approx(0.5)
    assert cal_perf["ece"] == pytest.approx(0.0, abs=1e-12)
    assert cal_perf["mce"] == pytest.approx(0.0, abs=1e-12)
    assert cal_perf["brier_score"] == pytest.approx(0.5, abs=1e-12)
    assert cal_perf["nll"] == pytest.approx(math.log(2.0), abs=1e-12)

    # Overconfident logits -> Newton-Raphson fits T > 1.0 and reduces NLL
    overconf_logits = [
        [6.0, 0.0, -1.0],
        [5.5, 0.2, -0.5],
        [5.0, 0.1, -0.8],
        [4.5, 0.5, -0.2],
        [0.0, 5.5, -0.5],
        [0.2, 5.0, -0.3],
    ]
    # 2 out of 6 wrong despite huge logit margin -> severely overconfident
    overconf_targets = [0, 0, 1, 0, 1, 0]
    raw_probs = [serve.score_decision_candidates(z, temperature=1.0)["probabilities"] for z in overconf_logits]
    before = serve.compute_calibration_metrics(raw_probs, overconf_targets, num_bins=15)

    t_opt = serve.fit_temperature_newton(overconf_logits, overconf_targets, max_iters=50)
    assert t_opt > 1.5

    cal_probs = [serve.score_decision_candidates(z, temperature=t_opt)["probabilities"] for z in overconf_logits]
    after = serve.compute_calibration_metrics(cal_probs, overconf_targets, num_bins=15)
    assert after["nll"] < before["nll"]
    assert after["ece"] < before["ece"]


def test_l5_escalation_gate() -> None:
    fast = serve.evaluate_escalation_gate(
        [0.92, 0.05, 0.03],
        min_confidence=0.70,
        min_margin=0.15,
        max_normalized_entropy=0.65,
    )
    assert fast["fast_accepted"] is True
    assert fast["reasons"] == []
    assert fast["confidence"] == pytest.approx(0.92, abs=1e-12)
    assert fast["margin"] == pytest.approx(0.87, abs=1e-12)
    assert fast["normalized_entropy"] < 0.65

    escalated = serve.evaluate_escalation_gate(
        [0.40, 0.35, 0.25],
        min_confidence=0.70,
        min_margin=0.15,
        max_normalized_entropy=0.65,
    )
    assert escalated["fast_accepted"] is False
    assert set(escalated["reasons"]) == {"low_confidence", "narrow_margin", "high_entropy"}
    assert escalated["confidence"] == pytest.approx(0.40, abs=1e-12)
    assert escalated["margin"] == pytest.approx(0.05, abs=1e-12)
    assert escalated["normalized_entropy"] > 0.65


# ---------------------------------------------------------------------------
# Layer 6: RLCD Calibrated Decision Loss, Proper Rewards & Masked Surrogates
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("rule", ["log", "brier", "spherical", "hybrid"])
def test_l6_calibrated_decision_loss_finite_difference_gradients(rule: str) -> None:
    logits = [1.25, -0.45, 0.80, -0.90]
    ref_logits = [0.50, 0.10, 0.35, -0.60]
    target = 2
    kl_coef = 0.25
    temperature = 1.4

    out = rl.calibrated_decision_loss(
        logits,
        target,
        rule=rule,
        kl_coef=kl_coef,
        temperature=temperature,
        ref_logits=ref_logits,
    )
    assert sum(out["probs"]) == pytest.approx(1.0, abs=1e-12)
    assert sum(out["d_logits"]) == pytest.approx(0.0, abs=1e-10)
    assert out["kl_anchor"] >= 0.0
    assert out["predicted_class"] == 0
    assert out["is_correct"] is False

    # Central finite-difference check on total_loss w.r.t. every candidate logit
    eps = 1e-6
    for i in range(len(logits)):
        lp = list(logits)
        lm = list(logits)
        lp[i] += eps
        lm[i] -= eps
        f_plus = rl.calibrated_decision_loss(
            lp, target, rule=rule, kl_coef=kl_coef, temperature=temperature, ref_logits=ref_logits
        )["total_loss"]
        f_minus = rl.calibrated_decision_loss(
            lm, target, rule=rule, kl_coef=kl_coef, temperature=temperature, ref_logits=ref_logits
        )["total_loss"]
        fd = (f_plus - f_minus) / (2.0 * eps)
        assert out["d_logits"][i] == pytest.approx(fd, abs=1e-5)

    # Shift-invariant zero KL when logits == ref_logits + const
    shifted_ref = [z + 3.5 for z in logits]
    out_zero_kl = rl.calibrated_decision_loss(
        logits, target, rule=rule, kl_coef=0.5, temperature=temperature, ref_logits=shifted_ref
    )
    assert out_zero_kl["kl_anchor"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.parametrize("rule", ["brier", "log", "spherical", "hybrid"])
def test_l6_rlcd_reward_strict_propriety(rule: str) -> None:
    true_q = [0.70, 0.20, 0.10]
    miscalibrated_p = [0.95, 0.03, 0.02]

    def expected_reward(p: list[float]) -> float:
        total = 0.0
        for y, qy in enumerate(true_q):
            r = rl.rlcd_reward(p, y, rule=rule)
            assert 0.0 <= r <= 1.0
            total += qy * r
        return total

    assert expected_reward(true_q) > expected_reward(miscalibrated_p)


def test_l6_masked_ppo_cispo_and_gspo_surrogates() -> None:
    new_lp = [-0.40, -0.70, -0.30, -0.80, -0.50]
    old_lp = [-0.45, -0.65, -0.35, -0.75, -0.55]
    adv = [1.2, -0.8, 0.5, 2.0, -1.5]
    mask = [1, 1, 0, 1, 0]

    # 1. Masked PPO-Clip: masked tokens receive exact 0.0 gradient
    ppo = rl.ppo_clip_loss_masked(new_lp, old_lp, adv, mask, clip_eps=0.2)
    assert ppo["log_prob_grads"][2] == 0.0
    assert ppo["log_prob_grads"][4] == 0.0
    assert all(math.isfinite(g) for g in ppo["log_prob_grads"])
    # Compare with compact active-only slice
    ppo_compact = rl.ppo_clip_loss_masked(
        [new_lp[0], new_lp[1], new_lp[3]],
        [old_lp[0], old_lp[1], old_lp[3]],
        [adv[0], adv[1], adv[3]],
        [True, True, True],
        clip_eps=0.2,
    )
    assert ppo["total_loss"] == pytest.approx(ppo_compact["total_loss"], abs=1e-6)
    assert ppo["log_prob_grads"][0] == pytest.approx(ppo_compact["log_prob_grads"][0], abs=1e-6)

    # All-masked PPO returns zero cleanly
    ppo_zero = rl.ppo_clip_loss_masked(new_lp, old_lp, adv, [0, 0, 0, 0, 0], clip_eps=0.2)
    assert ppo_zero["total_loss"] == 0.0
    assert ppo_zero["log_prob_grads"] == [0.0] * 5

    # 2. Masked CISPO: clipped token keeps non-zero gradient (detached clipped IS weight)
    # Force clipping: exp(-0.1 - (-0.8)) = exp(0.7) ~= 2.01 > 1 + 0.2
    big_new = [-0.10, -0.50, -0.20]
    big_old = [-0.80, -0.50, -0.90]
    big_adv = [1.0, 1.0, 1.0]
    big_mask = [1, 1, 0]
    ppo_clipped = rl.ppo_clip_loss_masked(big_new, big_old, big_adv, big_mask, clip_eps=0.2)
    cispo_clipped = rl.cispo_loss_masked(
        big_new, big_old, big_adv, big_mask, clip_eps_low=0.2, clip_eps_high=0.2
    )
    assert ppo_clipped["log_prob_grads"][0] == 0.0
    assert cispo_clipped["log_prob_grads"][0] == pytest.approx(-1.2 * 1.0 / 2.0, abs=1e-5)
    assert cispo_clipped["log_prob_grads"][2] == 0.0

    # 3. Masked GSPO with packed multi-sequence `seq_lens` + finite-difference gradient check
    g_new = [-0.50, -0.60, -0.40, -0.70, -0.55, -0.45, -0.80]
    g_old = [-0.52, -0.58, -0.41, -0.68, -0.52, -0.44, -0.79]
    g_adv = [1.0, 1.0, 1.0, -0.6, -0.6, -0.6, -0.6]
    g_mask = [1, 1, 0, 1, 0, 1, 1]
    seq_lens = [3, 4]

    gspo = rl.gspo_loss_masked(g_new, g_old, g_adv, g_mask, seq_lens=seq_lens, clip_eps=0.2)
    assert gspo["log_prob_grads"][2] == 0.0
    assert gspo["log_prob_grads"][4] == 0.0

    eps = 1e-3
    for i in range(len(g_new)):
        gp = list(g_new)
        gm = list(g_new)
        gp[i] += eps
        gm[i] -= eps
        l_plus = rl.gspo_loss_masked(gp, g_old, g_adv, g_mask, seq_lens=seq_lens, clip_eps=0.2)[
            "total_loss"
        ]
        l_minus = rl.gspo_loss_masked(gm, g_old, g_adv, g_mask, seq_lens=seq_lens, clip_eps=0.2)[
            "total_loss"
        ]
        fd = (l_plus - l_minus) / (2.0 * eps)
        assert gspo["log_prob_grads"][i] == pytest.approx(fd, abs=2e-3)

    # Mismatched seq_lens raises ValueError
    with pytest.raises(ValueError):
        rl.gspo_loss_masked(g_new, g_old, g_adv, g_mask, seq_lens=[3, 3], clip_eps=0.2)
