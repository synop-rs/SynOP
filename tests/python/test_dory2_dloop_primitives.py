"""End-to-end live tests for model-agnostic Householder Gated DeltaProduct (GDP),
AdaLN-RMSNorm, Adaptive-Delta state update, NAVER DLoop stage confidence gating,
RecurrentKvCacheMode slot allocation, and Elastic Depth Distillation Python APIs
(zero-NumPy pure SynOP).
"""

from __future__ import annotations

import math

import pytest

from synop import Tensor, compute, distill, nn, serve, serving_combos


def _det_values(count: int, seed: float = 0.0, scale: float = 0.5) -> list[float]:
    return [scale * math.sin(0.41 * (i + 1) + 1.37 * seed + 0.03 * (i % 7)) for i in range(count)]


def _ref_softplus(u: float) -> float:
    if u > 20.0:
        return u
    if u < -20.0:
        return math.exp(u)
    return math.log1p(math.exp(u))


def _ref_sigmoid(u: float) -> float:
    if u >= 0.0:
        z = math.exp(-u)
        return 1.0 / (1.0 + z)
    z = math.exp(u)
    return z / (1.0 + z)


def _ref_gdp(
    q: list[float],
    k: list[float],
    v: list[float],
    a: list[float],
    b: list[float],
    a_log: list[float],
    dt_bias: list[float],
    state: list[float],
    *,
    batch: int,
    seq_len: int,
    n_h: int,
    h_k: int,
    h_v: int,
    d_k: int,
    d_v: int,
    allow_neg_eigval: bool,
) -> tuple[list[float], list[float]]:
    st = list(state)
    out = [0.0] * (batch * seq_len * h_v * d_v)
    gva = h_v // h_k
    q_scale = 1.0 / math.sqrt(d_k)
    beta_scale = 2.0 if allow_neg_eigval else 1.0

    for bi in range(batch):
        for hv in range(h_v):
            hk = hv // gva
            neg_exp_a = -math.exp(a_log[hv])
            dtb = dt_bias[hv]
            s_off = (bi * h_v + hv) * d_k * d_v
            for t in range(seq_len):
                bt = bi * seq_len + t
                g = neg_exp_a * _ref_softplus(a[bt * h_v + hv] + dtb)
                decay = math.exp(g)
                for idx in range(d_k * d_v):
                    st[s_off + idx] *= decay

                for j in range(n_h):
                    btj = bt * n_h + j
                    k_off = (btj * h_k + hk) * d_k
                    v_off = (btj * h_v + hv) * d_v
                    b_off = btj * h_v + hv

                    ksq = sum(k[k_off + dk] * k[k_off + dk] for dk in range(d_k))
                    inv_k = 1.0 / math.sqrt(ksq + 1e-6)
                    k_hat = [k[k_off + dk] * inv_k for dk in range(d_k)]
                    beta = _ref_sigmoid(b[b_off]) * beta_scale

                    kv_mem = [0.0] * d_v
                    for dk in range(d_k):
                        row = s_off + dk * d_v
                        kh = k_hat[dk]
                        for dv in range(d_v):
                            kv_mem[dv] += st[row + dv] * kh

                    for dk in range(d_k):
                        row = s_off + dk * d_v
                        kh = k_hat[dk]
                        for dv in range(d_v):
                            delta = (v[v_off + dv] - kv_mem[dv]) * beta
                            st[row + dv] += kh * delta

                q_off = (bt * h_k + hk) * d_k
                qsq = sum(q[q_off + dk] * q[q_off + dk] for dk in range(d_k))
                inv_q = q_scale / math.sqrt(qsq + 1e-6)
                o_off = (bt * h_v + hv) * d_v
                for dk in range(d_k):
                    qh = q[q_off + dk] * inv_q
                    row = s_off + dk * d_v
                    for dv in range(d_v):
                        out[o_off + dv] += st[row + dv] * qh

    return out, st


# ---------------------------------------------------------------------------
# 1. Layer 1: Householder Gated DeltaProduct (GDP) Recurrence
# ---------------------------------------------------------------------------


def test_l1_gated_deltaproduct_nh1_matches_gated_deltanet() -> None:
    batch, seq_len, h_k, h_v, d_k, d_v = 2, 3, 2, 4, 4, 6
    q_vals = _det_values(batch * seq_len * h_k * d_k, seed=1.0)
    k_vals = _det_values(batch * seq_len * h_k * d_k, seed=2.0)
    v_vals = _det_values(batch * seq_len * h_v * d_v, seed=3.0)
    a_vals = _det_values(batch * seq_len * h_v, seed=4.0, scale=0.4)
    b_vals = _det_values(batch * seq_len * h_v, seed=5.0, scale=0.7)
    a_log_vals = _det_values(h_v, seed=6.0, scale=0.3)
    dt_bias_vals = _det_values(h_v, seed=7.0, scale=0.2)
    init_state_vals = _det_values(batch * h_v * d_k * d_v, seed=8.0, scale=0.25)

    q = Tensor.from_list(q_vals, [batch, seq_len, h_k, d_k])
    k_gdn = Tensor.from_list(k_vals, [batch, seq_len, h_k, d_k])
    v_gdn = Tensor.from_list(v_vals, [batch, seq_len, h_v, d_v])
    a = Tensor.from_list(a_vals, [batch, seq_len, h_v])
    b_gdn = Tensor.from_list(b_vals, [batch, seq_len, h_v])
    a_log = Tensor.from_list(a_log_vals, [h_v])
    dt_bias = Tensor.from_list(dt_bias_vals, [h_v])
    state_gdn = Tensor.from_list(init_state_vals, [batch, h_v, d_k, d_v])

    out_gdn = serving_combos.gated_deltanet_recurrence(
        q, k_gdn, v_gdn, a, b_gdn, a_log, dt_bias, state_gdn
    )

    # GDP with n_h=1 and allow_neg_eigval=False reduces identically to Gated DeltaNet
    k_gdp = Tensor.from_list(k_vals, [batch, seq_len, 1, h_k, d_k])
    v_gdp = Tensor.from_list(v_vals, [batch, seq_len, 1, h_v, d_v])
    b_gdp = Tensor.from_list(b_vals, [batch, seq_len, 1, h_v])
    state_gdp = Tensor.from_list(init_state_vals, [batch, h_v, d_k, d_v])

    out_gdp = compute.gated_deltaproduct_recurrence(
        q, k_gdp, v_gdp, a, b_gdp, a_log, dt_bias, state_gdp, allow_neg_eigval=False
    )

    assert out_gdp.shape == [batch, seq_len, h_v, d_v]
    assert state_gdp.shape == [batch, h_v, d_k, d_v]
    assert out_gdp.tolist() == pytest.approx(out_gdn.tolist(), abs=1e-5)
    assert state_gdp.tolist() == pytest.approx(state_gdn.tolist(), abs=1e-5)


@pytest.mark.parametrize("allow_neg_eigval", [True, False])
def test_l1_gated_deltaproduct_nh3_reference_and_streaming(allow_neg_eigval: bool) -> None:
    batch, seq_len, n_h, h_k, h_v, d_k, d_v = 2, 4, 3, 2, 4, 4, 5
    q_vals = _det_values(batch * seq_len * h_k * d_k, seed=10.0)
    k_vals = _det_values(batch * seq_len * n_h * h_k * d_k, seed=11.0)
    v_vals = _det_values(batch * seq_len * n_h * h_v * d_v, seed=12.0)
    a_vals = _det_values(batch * seq_len * h_v, seed=13.0, scale=0.4)
    b_vals = _det_values(batch * seq_len * n_h * h_v, seed=14.0, scale=0.9)
    a_log_vals = _det_values(h_v, seed=15.0, scale=0.25)
    dt_bias_vals = _det_values(h_v, seed=16.0, scale=0.2)
    init_state = _det_values(batch * h_v * d_k * d_v, seed=17.0, scale=0.2)

    ref_out, ref_state = _ref_gdp(
        q_vals,
        k_vals,
        v_vals,
        a_vals,
        b_vals,
        a_log_vals,
        dt_bias_vals,
        init_state,
        batch=batch,
        seq_len=seq_len,
        n_h=n_h,
        h_k=h_k,
        h_v=h_v,
        d_k=d_k,
        d_v=d_v,
        allow_neg_eigval=allow_neg_eigval,
    )

    q = Tensor.from_list(q_vals, [batch, seq_len, h_k, d_k])
    k = Tensor.from_list(k_vals, [batch, seq_len, n_h, h_k, d_k])
    v = Tensor.from_list(v_vals, [batch, seq_len, n_h, h_v, d_v])
    a = Tensor.from_list(a_vals, [batch, seq_len, h_v])
    b = Tensor.from_list(b_vals, [batch, seq_len, n_h, h_v])
    a_log = Tensor.from_list(a_log_vals, [h_v])
    dt_bias = Tensor.from_list(dt_bias_vals, [h_v])
    state = Tensor.from_list(init_state, [batch, h_v, d_k, d_v])

    out = compute.gated_deltaproduct_recurrence(
        q, k, v, a, b, a_log, dt_bias, state, allow_neg_eigval=allow_neg_eigval
    )
    assert out.shape == [batch, seq_len, h_v, d_v]
    assert out.tolist() == pytest.approx(ref_out, abs=1e-5)
    assert state.tolist() == pytest.approx(ref_state, abs=1e-5)

    # Also verify serving_combos alias produces identical result
    state_alias = Tensor.from_list(init_state, [batch, h_v, d_k, d_v])
    out_alias = serving_combos.gated_deltaproduct_recurrence(
        q, k, v, a, b, a_log, dt_bias, state_alias, allow_neg_eigval=allow_neg_eigval
    )
    assert out_alias.tolist() == pytest.approx(out.tolist(), abs=1e-6)
    assert state_alias.tolist() == pytest.approx(state.tolist(), abs=1e-6)

    # Verify token-by-token streaming (S=1 repeated seq_len times) matches chunked prefill (S=seq_len)
    state_step = Tensor.from_list(init_state, [batch, h_v, d_k, d_v])
    step_outs: list[list[float]] = []
    for t in range(seq_len):
        q_t = [
            q_vals[((bi * seq_len + t) * h_k + hk) * d_k + dk]
            for bi in range(batch)
            for hk in range(h_k)
            for dk in range(d_k)
        ]
        k_t = [
            k_vals[(((bi * seq_len + t) * n_h + j) * h_k + hk) * d_k + dk]
            for bi in range(batch)
            for j in range(n_h)
            for hk in range(h_k)
            for dk in range(d_k)
        ]
        v_t = [
            v_vals[(((bi * seq_len + t) * n_h + j) * h_v + hv) * d_v + dv]
            for bi in range(batch)
            for j in range(n_h)
            for hv in range(h_v)
            for dv in range(d_v)
        ]
        a_t = [a_vals[(bi * seq_len + t) * h_v + hv] for bi in range(batch) for hv in range(h_v)]
        b_t = [
            b_vals[((bi * seq_len + t) * n_h + j) * h_v + hv]
            for bi in range(batch)
            for j in range(n_h)
            for hv in range(h_v)
        ]
        o_t = compute.gated_deltaproduct_recurrence(
            Tensor.from_list(q_t, [batch, 1, h_k, d_k]),
            Tensor.from_list(k_t, [batch, 1, n_h, h_k, d_k]),
            Tensor.from_list(v_t, [batch, 1, n_h, h_v, d_v]),
            Tensor.from_list(a_t, [batch, 1, h_v]),
            Tensor.from_list(b_t, [batch, 1, n_h, h_v]),
            a_log,
            dt_bias,
            state_step,
            allow_neg_eigval=allow_neg_eigval,
        )
        step_outs.append(o_t.tolist())

    full_list = out.tolist()
    for bi in range(batch):
        for t in range(seq_len):
            for hv in range(h_v):
                for dv in range(d_v):
                    full_idx = ((bi * seq_len + t) * h_v + hv) * d_v + dv
                    step_idx = (bi * h_v + hv) * d_v + dv
                    assert step_outs[t][step_idx] == pytest.approx(full_list[full_idx], abs=1e-5)
    assert state_step.tolist() == pytest.approx(state.tolist(), abs=1e-5)


def test_l1_gated_deltaproduct_neg_eigval_differs_and_rejects_bad_shape() -> None:
    batch, seq_len, n_h, h_k, h_v, d_k, d_v = 1, 2, 3, 2, 2, 4, 4
    q = Tensor.from_list(_det_values(batch * seq_len * h_k * d_k, seed=21.0), [batch, seq_len, h_k, d_k])
    k = Tensor.from_list(_det_values(batch * seq_len * n_h * h_k * d_k, seed=22.0), [batch, seq_len, n_h, h_k, d_k])
    v = Tensor.from_list(_det_values(batch * seq_len * n_h * h_v * d_v, seed=23.0), [batch, seq_len, n_h, h_v, d_v])
    a = Tensor.from_list(_det_values(batch * seq_len * h_v, seed=24.0), [batch, seq_len, h_v])
    b = Tensor.from_list(_det_values(batch * seq_len * n_h * h_v, seed=25.0), [batch, seq_len, n_h, h_v])
    a_log = Tensor.from_list([0.1, -0.2], [h_v])
    dt_bias = Tensor.from_list([0.0, 0.1], [h_v])
    s_neg = Tensor.from_list([0.0] * (batch * h_v * d_k * d_v), [batch, h_v, d_k, d_v])
    s_pos = Tensor.from_list([0.0] * (batch * h_v * d_k * d_v), [batch, h_v, d_k, d_v])

    out_neg = compute.gated_deltaproduct_recurrence(
        q, k, v, a, b, a_log, dt_bias, s_neg, allow_neg_eigval=True
    )
    out_pos = compute.gated_deltaproduct_recurrence(
        q, k, v, a, b, a_log, dt_bias, s_pos, allow_neg_eigval=False
    )
    max_diff = max(abs(x - y) for x, y in zip(out_neg.tolist(), out_pos.tolist()))
    assert max_diff > 1e-3

    # Bad state shape raises ValueError
    bad_state = Tensor.from_list([0.0] * (batch * h_v * d_k * (d_v + 1)), [batch, h_v, d_k, d_v + 1])
    with pytest.raises(ValueError):
        compute.gated_deltaproduct_recurrence(q, k, v, a, b, a_log, dt_bias, bad_state)


# ---------------------------------------------------------------------------
# 2. Layer 1: AdaLN-RMSNorm
# ---------------------------------------------------------------------------


def test_l1_adaln_rmsnorm_identity_and_nonzero_modulation() -> None:
    batch, seq_len, hidden = 2, 3, 4
    x_vals = _det_values(batch * seq_len * hidden, seed=31.0, scale=1.2)
    w_vals = [1.0, 1.25, 0.75, 1.5]
    eps = 1e-5

    x = Tensor.from_list(x_vals, [batch, seq_len, hidden])
    w = Tensor.from_list(w_vals, [hidden])
    zero_scale = Tensor.from_list([0.0] * hidden, [hidden])
    zero_shift = Tensor.from_list([0.0] * hidden, [hidden])

    # Identity modulation (scale=0, shift=0) matches plain rmsnorm
    y_id = compute.adaln_rmsnorm(x, w, zero_scale, zero_shift, eps=eps)
    y_rms = compute.rmsnorm(x, w, eps=eps)
    assert y_id.shape == [batch, seq_len, hidden]
    assert y_id.tolist() == pytest.approx(y_rms.tolist(), abs=1e-5)

    # Nonzero 1D [D] broadcast modulation
    scale_1d_vals = [0.25, -0.4, 0.8, 0.1]
    shift_1d_vals = [-0.5, 0.3, 1.1, -0.2]
    y_1d = compute.adaln_rmsnorm(
        x,
        w,
        Tensor.from_list(scale_1d_vals, [hidden]),
        Tensor.from_list(shift_1d_vals, [hidden]),
        eps=eps,
    )
    rms_list = y_rms.tolist()
    expected_1d = [
        rms_list[i] * (1.0 + scale_1d_vals[i % hidden]) + shift_1d_vals[i % hidden]
        for i in range(len(rms_list))
    ]
    assert y_1d.tolist() == pytest.approx(expected_1d, abs=1e-5)

    # Nonzero per-row [B, S, D] modulation
    scale_full_vals = _det_values(batch * seq_len * hidden, seed=32.0, scale=0.6)
    shift_full_vals = _det_values(batch * seq_len * hidden, seed=33.0, scale=0.5)
    y_full = serving_combos.adaln_rmsnorm(
        x,
        w,
        Tensor.from_list(scale_full_vals, [batch, seq_len, hidden]),
        Tensor.from_list(shift_full_vals, [batch, seq_len, hidden]),
        eps=eps,
    )
    expected_full = [
        rms_list[i] * (1.0 + scale_full_vals[i]) + shift_full_vals[i]
        for i in range(len(rms_list))
    ]
    assert y_full.shape == [batch, seq_len, hidden]
    assert y_full.tolist() == pytest.approx(expected_full, abs=1e-5)

    # Negative eps or mismatched weight raises ValueError
    with pytest.raises(ValueError):
        compute.adaln_rmsnorm(x, w, zero_scale, zero_shift, eps=-1e-5)
    with pytest.raises(ValueError):
        compute.adaln_rmsnorm(x, Tensor.from_list([1.0, 1.0], [2]), zero_scale, zero_shift)


# ---------------------------------------------------------------------------
# 3. Layer 1: Adaptive-Delta State Update
# ---------------------------------------------------------------------------


def test_l1_adaptive_delta_state_update_scalar_and_vector() -> None:
    batch, seq_len, hidden = 2, 3, 4
    n_elems = batch * seq_len * hidden
    s_vals = _det_values(n_elems, seed=41.0, scale=1.0)
    p_vals = _det_values(n_elems, seed=42.0, scale=1.0)
    state = Tensor.from_list(s_vals, [batch, seq_len, hidden])
    proposal = Tensor.from_list(p_vals, [batch, seq_len, hidden])

    # Scalar gate [B, S, 1] + scalar alpha [1]
    gate_scalar_vals = _det_values(batch * seq_len, seed=43.0, scale=1.5)
    alpha_scalar_vals = [0.35]
    out_scalar = compute.adaptive_delta_state_update(
        state,
        proposal,
        Tensor.from_list(gate_scalar_vals, [batch, seq_len, 1]),
        Tensor.from_list(alpha_scalar_vals, [1]),
    )
    alpha_sp = _ref_softplus(alpha_scalar_vals[0])
    expected_scalar = [
        s_vals[i] + _ref_sigmoid(gate_scalar_vals[i // hidden]) * alpha_sp * (p_vals[i] - s_vals[i])
        for i in range(n_elems)
    ]
    assert out_scalar.shape == [batch, seq_len, hidden]
    assert out_scalar.tolist() == pytest.approx(expected_scalar, abs=1e-5)

    # Vector gate [B, S, D] + vector alpha [D] (including softplus extreme regimes >20 and <-20)
    gate_vec_vals = _det_values(n_elems, seed=44.0, scale=2.0)
    alpha_vec_vals = [-25.0, -0.5, 0.7, 25.0]
    out_vec = serving_combos.adaptive_delta_state_update(
        state,
        proposal,
        Tensor.from_list(gate_vec_vals, [batch, seq_len, hidden]),
        Tensor.from_list(alpha_vec_vals, [hidden]),
    )
    alpha_vec_sp = [_ref_softplus(u) for u in alpha_vec_vals]
    expected_vec = [
        s_vals[i] + _ref_sigmoid(gate_vec_vals[i]) * alpha_vec_sp[i % hidden] * (p_vals[i] - s_vals[i])
        for i in range(n_elems)
    ]
    assert out_vec.shape == [batch, seq_len, hidden]
    assert out_vec.tolist() == pytest.approx(expected_vec, abs=1e-4)

    # Invalid gate last dimension raises ValueError
    with pytest.raises(ValueError):
        compute.adaptive_delta_state_update(
            state,
            proposal,
            Tensor.from_list([0.0] * (batch * seq_len * 2), [batch, seq_len, 2]),
            Tensor.from_list([0.5], [1]),
        )


# ---------------------------------------------------------------------------
# 4. Layer 3: NAVER DLoop Stage Confidence
# ---------------------------------------------------------------------------


def test_l3_dloop_stage_confidence_metrics_and_validation() -> None:
    probs = [0.8, 0.5, 0.9]
    exp_sum_lp = math.log(0.8) + math.log(0.5) + math.log(0.9)
    exp_mean_lp = exp_sum_lp / 3.0
    exp_prod = 0.8 * 0.5 * 0.9

    c_default = nn.dloop_stage_confidence(probs)
    c_sum = nn.dloop_stage_confidence(probs, metric="sum_log_prob")
    c_mean = nn.dloop_stage_confidence(probs, metric="mean_log_prob")
    c_prod = nn.dloop_stage_confidence(probs, metric="product_prob")

    assert c_default == pytest.approx(exp_sum_lp, abs=1e-6)
    assert c_sum == pytest.approx(exp_sum_lp, abs=1e-6)
    assert c_mean == pytest.approx(exp_mean_lp, abs=1e-6)
    assert c_prod == pytest.approx(exp_prod, abs=1e-6)
    assert c_sum <= 0.0
    assert 0.0 <= c_prod <= 1.0

    # Zero probability stays finite via epsilon clamp for log metrics and equals 0 for product_prob
    z_sum = nn.dloop_stage_confidence([0.0, 1.0], metric="sum_log_prob")
    assert math.isfinite(z_sum) and z_sum < 0.0
    assert nn.dloop_stage_confidence([0.0, 1.0], metric="product_prob") == 0.0

    # Invalid metric name & invalid probability inputs raise ValueError
    with pytest.raises(ValueError):
        nn.dloop_stage_confidence(probs, metric="invalid_metric")
    with pytest.raises(ValueError):
        nn.dloop_stage_confidence([], metric="sum_log_prob")
    with pytest.raises(ValueError):
        nn.dloop_stage_confidence([-0.1, 0.5], metric="product_prob")
    with pytest.raises(ValueError):
        nn.dloop_stage_confidence([0.5, float("nan")], metric="sum_log_prob")
    with pytest.raises(ValueError):
        nn.dloop_stage_confidence([float("inf")], metric="mean_log_prob")
    with pytest.raises(ValueError):
        nn.dloop_stage_confidence([float("-inf")], metric="product_prob")


# ---------------------------------------------------------------------------
# 5. Layer 5: RecurrentKvCacheMode Effective Slots
# ---------------------------------------------------------------------------


def test_l5_recurrent_kv_effective_slots() -> None:
    assert serve.recurrent_kv_effective_slots("per_loop", 4) == 4
    assert serve.recurrent_kv_effective_slots("per_loop", 8) == 8
    assert serve.recurrent_kv_effective_slots("per_loop", 1) == 1
    assert serve.recurrent_kv_effective_slots("per_loop", 0) == 1

    assert serve.recurrent_kv_effective_slots("last_loop", 4) == 1
    assert serve.recurrent_kv_effective_slots("last_loop", 8) == 1
    assert serve.recurrent_kv_effective_slots("last_loop", 1) == 1

    # Case-insensitive & hyphen aliases + serving_combos re-export
    assert serve.recurrent_kv_effective_slots("PER-LOOP", 6) == 6
    assert serving_combos.recurrent_kv_effective_slots("last-loop", 6) == 1

    with pytest.raises(ValueError):
        serve.recurrent_kv_effective_slots("unknown_mode", 4)


# ---------------------------------------------------------------------------
# 6 & 7. Layer 6: Elastic Depth Distillation Schedule & Step
# ---------------------------------------------------------------------------


def test_l6_depth_ladder_schedule() -> None:
    assert distill.depth_ladder_schedule(4) == [(1, 2), (2, 3), (3, 4)]
    assert distill.depth_ladder_schedule(4, mode="ladder") == [(1, 2), (2, 3), (3, 4)]
    assert distill.depth_ladder_schedule(4, mode="top_teacher") == [(1, 4), (2, 4), (3, 4)]
    assert distill.depth_ladder_schedule(2, mode="ladder") == [(1, 2)]
    assert distill.depth_ladder_schedule(2, mode="top_teacher") == [(1, 2)]

    with pytest.raises(ValueError):
        distill.depth_ladder_schedule(1, mode="ladder")
    with pytest.raises(ValueError):
        distill.depth_ladder_schedule(4, mode="invalid_mode")


@pytest.mark.parametrize("divergence", ["forward_kl", "reverse_kl", "jsd", "skew_kl"])
def test_l6_depth_distillation_step_finite_difference_gradients(divergence: str) -> None:
    student_logits = [1.15, -0.40, 0.75, -0.95, 0.20]
    teacher_logits = [0.60, 0.90, -0.25, -0.50, 0.10]
    anchor_logits = [0.30, -0.10, 0.55, -0.40, 0.05]
    target_token = 1
    temperature = 1.6
    kl_weight = 1.2
    ce_weight = 0.35
    anchor_kl_weight = 0.15

    out = distill.depth_distillation_step(
        student_logits,
        teacher_logits,
        student_depth=1,
        teacher_depth=2,
        max_loops=4,
        temperature=temperature,
        mode="ladder",
        divergence=divergence,
        kl_weight=kl_weight,
        ce_weight=ce_weight,
        anchor_kl_weight=anchor_kl_weight,
        anchor_logits=anchor_logits,
        target_token=target_token,
    )

    expected_keys = {
        "student_depth",
        "teacher_depth",
        "kl_loss",
        "ce_loss",
        "anchor_kl_loss",
        "total_loss",
        "teacher_student_top1_match",
        "self_spec_accept_prob",
        "d_student_logits",
    }
    assert set(out.keys()) == expected_keys
    assert out["student_depth"] == 1
    assert out["teacher_depth"] == 2
    assert out["kl_loss"] >= 0.0
    assert out["ce_loss"] > 0.0
    assert out["anchor_kl_loss"] >= 0.0
    assert out["total_loss"] == pytest.approx(
        kl_weight * out["kl_loss"] + ce_weight * out["ce_loss"] + anchor_kl_weight * out["anchor_kl_loss"],
        abs=1e-12,
    )
    assert out["teacher_student_top1_match"] is False
    assert 0.0 <= out["self_spec_accept_prob"] <= 1.0
    assert len(out["d_student_logits"]) == len(student_logits)
    assert sum(out["d_student_logits"]) == pytest.approx(0.0, abs=1e-10)

    # Central finite-difference check on total_loss w.r.t. every student logit
    eps = 1e-6
    for i in range(len(student_logits)):
        sp = list(student_logits)
        sm = list(student_logits)
        sp[i] += eps
        sm[i] -= eps
        l_plus = distill.depth_distillation_step(
            sp,
            teacher_logits,
            student_depth=1,
            teacher_depth=2,
            max_loops=4,
            temperature=temperature,
            mode="ladder",
            divergence=divergence,
            kl_weight=kl_weight,
            ce_weight=ce_weight,
            anchor_kl_weight=anchor_kl_weight,
            anchor_logits=anchor_logits,
            target_token=target_token,
        )["total_loss"]
        l_minus = distill.depth_distillation_step(
            sm,
            teacher_logits,
            student_depth=1,
            teacher_depth=2,
            max_loops=4,
            temperature=temperature,
            mode="ladder",
            divergence=divergence,
            kl_weight=kl_weight,
            ce_weight=ce_weight,
            anchor_kl_weight=anchor_kl_weight,
            anchor_logits=anchor_logits,
            target_token=target_token,
        )["total_loss"]
        fd = (l_plus - l_minus) / (2.0 * eps)
        assert out["d_student_logits"][i] == pytest.approx(fd, abs=1e-5)


def test_l6_depth_distillation_step_invariants_and_validation() -> None:
    logits = [0.5, 2.0, -1.0, 0.25]
    # Identical student and teacher => 0 KL, top1 match True, self-spec acceptance probability 1.0
    out = distill.depth_distillation_step(
        logits,
        logits,
        student_depth=2,
        teacher_depth=4,
        max_loops=4,
        mode="top_teacher",
    )
    assert out["student_depth"] == 2
    assert out["teacher_depth"] == 4
    assert out["kl_loss"] == pytest.approx(0.0, abs=1e-12)
    assert out["ce_loss"] == 0.0
    assert out["anchor_kl_loss"] == 0.0
    assert out["total_loss"] == pytest.approx(0.0, abs=1e-12)
    assert out["teacher_student_top1_match"] is True
    assert out["self_spec_accept_prob"] == pytest.approx(1.0, abs=1e-12)
    assert out["d_student_logits"] == pytest.approx([0.0] * len(logits), abs=1e-12)

    # Validation checks
    with pytest.raises(ValueError):
        distill.depth_distillation_step(logits, logits, student_depth=3, teacher_depth=2, max_loops=4)
    with pytest.raises(ValueError):
        distill.depth_distillation_step(logits, logits, student_depth=0, teacher_depth=2, max_loops=4)
    with pytest.raises(ValueError):
        distill.depth_distillation_step(logits, [0.1, 0.2])
    with pytest.raises(ValueError):
        distill.depth_distillation_step(logits, logits, target_token=99)
    with pytest.raises(ValueError):
        distill.depth_distillation_step(logits, logits, divergence="unknown_div")
    with pytest.raises(ValueError):
        distill.depth_distillation_step([float("nan"), 0.0], [0.0, 0.0])
