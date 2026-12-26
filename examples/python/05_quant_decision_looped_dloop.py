"""SynOP Zero-NumPy Python Example 05:
Causal Softmax, FP8 Quantization, Householder Gated DeltaProduct (GDP),
AdaLN-RMSNorm, Adaptive-Delta Looping, NAVER DLoop Confidence, LastLoop KV Slots,
Calibrated Decisions + Escalation Gate, RLCD, Elastic Depth Distillation, and
SynOP Central Hub Transpilation.

Strictly zero external Python ML/numeric dependencies (no numpy, torch, scipy, jax).

Run:
    CUDA_VISIBLE_DEVICES= PYTHONPATH=python python examples/python/05_quant_decision_looped_dloop.py
"""

from __future__ import annotations

import math

import synop
from synop import compute, distill, nn, rl, serve, translate


def _wave(length: int, seed: float, bias: float = 0.0, scale: float = 0.5) -> list[float]:
    return [math.sin((i + 1) * 0.37 + seed) * scale + bias for i in range(length)]


def main() -> None:
    print(
        f"=== SynOP Python Zero-NumPy Quickstart "
        f"(version={synop.__version__}, abi=0x{synop.abi_version():08x}, "
        f"core_ops={synop.core_op_count()}) ==="
    )

    # 1. Causal Masked Attention Softmax (pure Rust Tensor, zero NumPy)
    neg_inf = float("-inf")
    masked_scores = synop.Tensor.from_list(
        [
            0.5, neg_inf, neg_inf,
            0.1, 0.8, neg_inf,
            -0.2, 0.3, 1.5,
        ],
        [3, 3],
    )
    probs = compute.softmax(masked_scores).tolist()
    assert all(math.isfinite(v) for v in probs)
    assert abs(probs[0] - 1.0) < 1e-5 and probs[1] == 0.0 and probs[2] == 0.0
    print(
        "1. Causal Softmax [3x3]: "
        f"row0={[round(v, 4) for v in probs[0:3]]}, "
        f"row1={[round(v, 4) for v in probs[3:6]]}"
    )

    # 2. Layer 1 FP8 E4M3 Quantization + Scaled Linear
    w_data = [((i % 11) - 5) * 0.05 for i in range(2 * 32)]
    x_data = [((i % 7) - 3) * 0.1 for i in range(32)]
    w = synop.Tensor.from_list(w_data, [2, 32])
    x = synop.Tensor.from_list(x_data, [1, 32])
    w_fp8, w_scale = compute.quantize_fp8_e4m3(w, per_channel=True)
    y_fp8 = compute.fp8_scaled_linear(x, w_fp8, w_scale, is_e5m2=False, bias=None)
    y_vals = y_fp8.tolist()
    assert all(math.isfinite(v) for v in y_vals)
    print(f"2. FP8 E4M3 ScaledLinear [1x32 -> 1x2]: {[round(v, 5) for v in y_vals]}")

    # 3. Householder Gated DeltaProduct (n_h=3) + AdaLN-RMSNorm + Adaptive-Delta
    batch, seq_len, n_h, h_k, h_v, d_k, d_v = 1, 3, 3, 2, 4, 4, 2
    q = synop.Tensor.from_list(_wave(batch * seq_len * h_k * d_k, 1.1), [batch, seq_len, h_k, d_k])
    k = synop.Tensor.from_list(
        _wave(batch * seq_len * n_h * h_k * d_k, 2.3), [batch, seq_len, n_h, h_k, d_k]
    )
    v = synop.Tensor.from_list(
        _wave(batch * seq_len * n_h * h_v * d_v, 3.7), [batch, seq_len, n_h, h_v, d_v]
    )
    a = synop.Tensor.from_list(_wave(batch * seq_len * h_v, 4.9, -2.5, 0.25), [batch, seq_len, h_v])
    b = synop.Tensor.from_list(
        _wave(batch * seq_len * n_h * h_v, 5.5, 1.0, 0.4), [batch, seq_len, n_h, h_v]
    )
    a_log = synop.Tensor.from_list([-2.0, -1.5, -2.2, -1.8], [h_v])
    dt_bias = synop.Tensor.from_list([-0.8, -1.0, -0.5, -1.2], [h_v])
    gdp_state = synop.Tensor.from_list([0.0] * (batch * h_v * d_k * d_v), [batch, h_v, d_k, d_v])
    gdp_out = compute.gated_deltaproduct_recurrence(
        q, k, v, a, b, a_log, dt_bias, gdp_state, allow_neg_eigval=True
    )
    gdp_vals = gdp_out.tolist()

    h_in = synop.Tensor.from_list([0.8, -0.4, 1.2, 0.3, -0.6, 0.9, 0.2, -1.1], [2, 4])
    norm_w = synop.Tensor.from_list([1.0, 1.0, 1.0, 1.0], [4])
    scale = synop.Tensor.from_list([0.15, -0.10, 0.20, 0.05], [4])
    shift = synop.Tensor.from_list([0.02, -0.03, 0.01, 0.04], [4])
    normed = compute.adaln_rmsnorm(h_in, norm_w, scale, shift, eps=1e-6)
    gate_logits = synop.Tensor.from_list([0.6, -0.4], [2, 1])
    base_alpha = synop.Tensor.from_list([0.2, 0.4, -0.1, 0.3], [4])
    next_state = compute.adaptive_delta_state_update(h_in, normed, gate_logits, base_alpha)
    ns_vals = next_state.tolist()
    print(
        f"3. GDP(n_h=3) out[0..2]={[round(v, 4) for v in gdp_vals[:2]]} | "
        f"AdaLN+AdaptiveDelta state[0..4]={[round(v, 4) for v in ns_vals[:4]]}"
    )

    # 4. NAVER DLoop Stage Confidence + Recurrent LastLoop KV Slots
    draft_probs = [0.92, 0.85, 0.78]
    c_sum = nn.dloop_stage_confidence(draft_probs, metric="sum_log_prob")
    c_mean = nn.dloop_stage_confidence(draft_probs, metric="mean_log_prob")
    c_prod = nn.dloop_stage_confidence(draft_probs, metric="product_prob")
    slots_per = serve.recurrent_kv_effective_slots("per_loop", 4)
    slots_last = serve.recurrent_kv_effective_slots("last_loop", 4)
    assert slots_per == 4 and slots_last == 1
    print(
        f"4. NAVER DLoop conf(sum={c_sum:.4f}, mean={c_mean:.4f}, prod={c_prod:.4f}) | "
        f"KV slots PerLoop={slots_per} -> LastLoop={slots_last}"
    )

    # 5. Calibrated Decision Scoring & System-2 Escalation Gate
    scored = serve.score_decision_candidates([0.3, 2.4, -0.5], temperature=1.0)
    gate_fast = serve.evaluate_escalation_gate(
        scored["probabilities"], min_confidence=0.75, min_margin=0.25, max_normalized_entropy=0.60
    )
    gate_esc = serve.evaluate_escalation_gate(
        [0.36, 0.34, 0.30], min_confidence=0.75, min_margin=0.25, max_normalized_entropy=0.60
    )
    assert gate_fast["fast_accepted"] is True and gate_esc["fast_accepted"] is False
    print(
        f"5. Calibrated Decision best={scored['best_index']} conf={scored['confidence']:.4f} | "
        f"fast_accept={gate_fast['fast_accepted']}, ambiguous_fast_accept={gate_esc['fast_accepted']}"
    )

    # 6. Layer 6 RLCD Proper Scoring Loss + Elastic Depth Distillation (Ladder k <- k+1)
    rlcd = rl.calibrated_decision_loss(
        [0.6, 1.4, -0.3],
        target_class=1,
        rule="hybrid",
        kl_coef=0.1,
        temperature=1.0,
        ref_logits=[0.2, 0.5, 0.1],
    )
    reward = rl.rlcd_reward(rlcd["probs"], target_class=1, rule="brier")
    ladder = distill.depth_ladder_schedule(4, mode="ladder")
    dd = distill.depth_distillation_step(
        student_logits=[0.6, 1.1, -0.2, 0.1],
        teacher_logits=[0.4, 1.5, -0.3, 0.0],
        student_depth=1,
        teacher_depth=2,
        max_loops=4,
        temperature=1.25,
        mode="ladder",
        divergence="forward_kl",
        kl_weight=1.0,
        ce_weight=0.25,
        anchor_kl_weight=0.05,
        anchor_logits=[0.2, 2.0, -0.4, -0.1],
        target_token=1,
    )
    print(
        f"6. RLCD loss={rlcd['total_loss']:.5f} (kl={rlcd['kl_anchor']:.5f}, brier_reward={reward:.4f}) | "
        f"DepthDistill(ladder={ladder}) total_loss={dd['total_loss']:.5f}, "
        f"self_spec_accept={dd['self_spec_accept_prob']:.4f}"
    )

    # 7. SynOP Central Hub Cross-Framework Transpiler
    rule = translate.translate_symbol_through_hub("pytorch", "F.silu", "jax_flax_linen")
    print(f"7. Central Hub rewrite (pytorch F.silu -> jax_flax_linen): {rule}")


if __name__ == "__main__":
    main()
