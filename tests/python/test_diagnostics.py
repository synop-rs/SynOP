"""End-to-end live tests for `synop.inspect` Deep Diagnostics Suite:
- JacobianLens (exact Jacobi SVD, JVP materialization, matrix-free Hutchinson/Rayleigh-Ritz,
  4-layer dynamical isometry, input/output L2 sensitivity map)
- GradientChecker (Forward1st vs Central2nd vs Richardson4th accuracy, Jacobian check,
  matrix-free VJP/JVP adjoint check catching sign-flip bug, Hessian symmetry, gradgradcheck,
  bitwise determinism, and Python exception propagation)
- NormChecker (multi-norm + 2D spectral/stable-rank, NaN detection, online Welford spike
  detection, update-to-weight ratio alert, adjacent-layer flow ratio, clip saturation)
- DiagnosticsSuite (incremental layer/Jacobian/gradcheck recording, `has_critical`,
  RFC 8259 `json.loads`, Markdown, self-contained `<svg` HTML + Jupyter `_repr_html_()`)
"""

from __future__ import annotations

import json
import math

import pytest

import synop
from synop.inspect import (
    DiagnosticsSuite,
    GradientChecker,
    JacobianLens,
    NormChecker,
)


# ============================================================================
# 1. JacobianLens
# ============================================================================


def test_jacobian_lens_exact_matrix_and_jvp():
    # 3x2 matrix with orthogonal columns of lengths 5.0 and 2.0
    # J = [[3, 0], [4, 0], [0, 2]] -> singular values [5.0, 2.0]
    jac = [
        3.0, 0.0,
        4.0, 0.0,
        0.0, 2.0,
    ]
    rep = JacobianLens.analyze_exact_matrix(jac, out_dim=3, in_dim=2)
    assert rep["is_exact"] is True
    assert rep["in_dim"] == 2
    assert rep["out_dim"] == 3
    assert rep["sigma_max"] == pytest.approx(5.0, rel=1e-12)
    assert rep["sigma_min"] == pytest.approx(2.0, rel=1e-12)
    assert rep["condition_number"] == pytest.approx(2.5, rel=1e-12)
    assert rep["frobenius_norm_sq"] == pytest.approx(29.0, rel=1e-12)
    assert rep["frobenius_norm"] == pytest.approx(math.sqrt(29.0), rel=1e-12)
    assert rep["mean_squared_gain_chi1"] == pytest.approx(29.0 / 2.0, rel=1e-12)
    assert rep["stable_rank"] == pytest.approx(29.0 / 25.0, rel=1e-12)
    assert 1.0 < rep["effective_rank"] < 2.0

    # Same operator via JVP callback
    def jvp(v: list[float]) -> list[float]:
        return [3.0 * v[0], 4.0 * v[0], 2.0 * v[1]]

    rep_jvp = JacobianLens.analyze_exact_from_jvp(2, 3, jvp)
    assert rep_jvp["is_exact"] is True
    assert rep_jvp["sigma_max"] == pytest.approx(5.0, rel=1e-12)
    assert rep_jvp["sigma_min"] == pytest.approx(2.0, rel=1e-12)


def test_jacobian_lens_matrix_free():
    # Diagonal 10x10 linear map with known top singular values
    diag = [10.0, 6.0, 3.0, 1.5, 1.0, 0.8, 0.5, 0.3, 0.2, 0.1]
    exact_fro_sq = sum(d * d for d in diag)

    def jvp(v: list[float]) -> list[float]:
        return [d * x for d, x in zip(diag, v)]

    def vjp(u: list[float]) -> list[float]:
        return [d * y for d, y in zip(diag, u)]

    lens = JacobianLens(power_iters=40, top_k=4, hutchinson_probes=64, seed=12345)
    rep = lens.analyze_matrix_free(10, 10, jvp, vjp)
    assert rep["is_exact"] is False
    assert rep["sigma_max"] == pytest.approx(10.0, rel=1e-3)
    assert rep["singular_values"][1] == pytest.approx(6.0, rel=1e-2)
    # Rademacher Hutchinson on diagonal matrix is exact: ||J z||_2^2 = sum(d_i^2 * (+-1)^2) = ||J||_F^2
    assert rep["frobenius_norm_sq"] == pytest.approx(exact_fro_sq, rel=1e-10)


def test_jacobian_lens_dynamical_isometry_detects_vanishing_and_exploding():
    def make_scaled_layer(scale: float):
        def jvp(v: list[float]) -> list[float]:
            return [scale * x for x in v]

        def vjp(u: list[float]) -> list[float]:
            return [scale * y for y in u]

        return jvp, vjp

    j0, v0 = make_scaled_layer(1.0)     # healthy orthogonal
    j1, v1 = make_scaled_layer(1e-4)    # vanishing (< 1e-3)
    j2, v2 = make_scaled_layer(250.0)   # exploding (> 1e2)
    j3, v3 = make_scaled_layer(0.95)    # healthy

    lens = JacobianLens()
    profile = lens.analyze_dynamical_isometry(
        [
            ("embed", 4, 4, j0, v0),
            ("bottleneck_vanish", 4, 4, j1, v1),
            ("mlp_explode", 4, 4, j2, v2),
            ("head", 4, 4, j3, v3),
        ]
    )
    assert len(profile["layers"]) == 4
    assert profile["worst_vanishing_layer"] == 1
    assert profile["worst_exploding_layer"] == 2
    expected_total_log = math.log(1.0) + math.log(1e-4) + math.log(250.0) + math.log(0.95)
    assert profile["total_log_gain"] == pytest.approx(expected_total_log, rel=1e-9)
    assert profile["layers"][1]["layer_name"] == "bottleneck_vanish"
    assert profile["layers"][1]["sigma_max"] == pytest.approx(1e-4, rel=1e-12)
    assert profile["layers"][2]["sigma_max"] == pytest.approx(250.0, rel=1e-12)


def test_jacobian_lens_sensitivity_from_matrix():
    # 2x3 matrix: col 2 has largest norm (sqrt(3^2+4^2)=5), col 0 has norm 1, col 1 has norm 2
    jac = [
        1.0, 0.0, 3.0,
        0.0, 2.0, 4.0,
    ]
    sens = JacobianLens.sensitivity_from_matrix(jac, out_dim=2, in_dim=3, top_k=2)
    assert sens["in_dim"] == 3
    assert sens["out_dim"] == 2
    assert sens["input_l2_sensitivities"] == pytest.approx([1.0, 2.0, 5.0], rel=1e-12)
    assert sens["output_l2_sensitivities"] == pytest.approx(
        [math.sqrt(10.0), math.sqrt(20.0)], rel=1e-12
    )
    top = sens["top_influential_inputs"]
    assert len(top) == 2
    assert top[0][0] == 2 and top[0][1] == pytest.approx(5.0, rel=1e-12)
    assert top[1][0] == 1 and top[1][1] == pytest.approx(2.0, rel=1e-12)


# ============================================================================
# 2. GradientChecker
# ============================================================================


def test_gradient_checker_richardson4th_beats_central2nd():
    # Smooth strongly nonlinear scalar function: f(x) = sum(sin(2*x_i) + exp(0.5*x_i) + x_i^5)
    def f(x: list[float]) -> float:
        return sum(math.sin(2.0 * xi) + math.exp(0.5 * xi) + xi**5 for xi in x)

    def grad_f(x: list[float]) -> list[float]:
        return [2.0 * math.cos(2.0 * xi) + 0.5 * math.exp(0.5 * xi) + 5.0 * (xi**4) for xi in x]

    x = [0.7, -0.4, 1.1, 0.25]
    analytic = grad_f(x)

    # Deliberately coarse step h=0.05 to highlight O(h^4) vs O(h^2) truncation error
    central = GradientChecker(method="central2nd", eps=0.05, rtol=1e-4, atol=1e-5)
    richardson = GradientChecker(method="richardson4th", eps=0.05, rtol=1e-4, atol=1e-5)

    rep_c2 = central.check_scalar_grad(x, analytic, f)
    rep_r4 = richardson.check_scalar_grad(x, analytic, f)

    assert rep_c2["method"] == "Central2nd"
    assert rep_r4["method"] == "Richardson4th"
    assert rep_r4["passed"] is True
    # Richardson 4th must be orders of magnitude more accurate than Central 2nd at h=0.05
    assert rep_r4["max_abs_err"] < rep_c2["max_abs_err"] * 1e-3

    # Corrupt index 2 and verify mismatch detection
    bad_grad = list(analytic)
    bad_grad[2] += 0.25
    rep_bad = richardson.check_scalar_grad(x, bad_grad, f)
    assert rep_bad["passed"] is False
    assert rep_bad["worst_index"] == 2


def test_gradient_checker_jacobian_adjoint_hessian_gradgrad_determinism():
    # 1. check_jacobian on f(x) = [x0^2 + sin(x1), x0*x1 + cos(x2)]
    def f_vec(x: list[float]) -> list[float]:
        return [x[0] ** 2 + math.sin(x[1]), x[0] * x[1] + math.cos(x[2])]

    x = [1.2, -0.5, 0.8]
    analytic_jac = [
        2.0 * x[0], math.cos(x[1]), 0.0,
        x[1], x[0], -math.sin(x[2]),
    ]
    gc = GradientChecker(method="richardson4th", rtol=1e-6, atol=1e-7)
    jrep = gc.check_jacobian(x, 2, analytic_jac, f_vec)
    assert jrep["passed"] is True
    assert jrep["num_elements"] == 6
    assert jrep["max_abs_err"] < 1e-9

    # 2. check_adjoint_vjp_jvp: valid pair passes; sign-flip bug in VJP fails!
    # A (2x3) = [[1.5, -2.0, 0.5], [0.25, 3.0, -1.25]]
    a_rows = [[1.5, -2.0, 0.5], [0.25, 3.0, -1.25]]

    def jvp(v: list[float]) -> list[float]:
        return [sum(a_rows[r][c] * v[c] for c in range(3)) for r in range(2)]

    def vjp_good(u: list[float]) -> list[float]:
        return [sum(a_rows[r][c] * u[r] for r in range(2)) for c in range(3)]

    def vjp_sign_flip_bug(u: list[float]) -> list[float]:
        out = vjp_good(u)
        out[1] = -out[1]  # subtle sign-flip bug on coordinate 1
        return out

    adj_ok = gc.check_adjoint_vjp_jvp(3, 2, jvp, vjp_good)
    assert adj_ok["passed"] is True
    assert adj_ok["max_abs_err"] < 1e-12

    adj_bug = gc.check_adjoint_vjp_jvp(3, 2, jvp, vjp_sign_flip_bug)
    assert adj_bug["passed"] is False
    assert adj_bug["max_abs_err"] > 1e-2

    # 3. check_hessian_symmetry: symmetric passes, asymmetric fails
    sym = [[4.0, 1.0, -0.5], [1.0, 3.0, 0.2], [-0.5, 0.2, 2.0]]
    asym = [[4.0, 1.0, -0.5], [-1.0, 3.0, 0.2], [-0.5, 0.2, 2.0]]

    def hvp_sym(v: list[float]) -> list[float]:
        return [sum(sym[r][c] * v[c] for c in range(3)) for r in range(3)]

    def hvp_asym(v: list[float]) -> list[float]:
        return [sum(asym[r][c] * v[c] for c in range(3)) for r in range(3)]

    assert gc.check_hessian_symmetry(3, hvp_sym)["passed"] is True
    assert gc.check_hessian_symmetry(3, hvp_asym)["passed"] is False

    # 4. check_gradgrad on f(x) = sum(x_i^3) + x0*x1 => grad = [3x0^2 + x1, 3x1^2 + x0, 3x2^2]
    #    H(x) v = [6 x0 v0 + v1, v0 + 6 x1 v1, 6 x2 v2]
    def grad_fn(pt: list[float]) -> list[float]:
        return [3.0 * pt[0] ** 2 + pt[1], 3.0 * pt[1] ** 2 + pt[0], 3.0 * pt[2] ** 2]

    v = [0.3, -0.7, 0.5]
    analytic_hvp = [6.0 * x[0] * v[0] + v[1], v[0] + 6.0 * x[1] * v[1], 6.0 * x[2] * v[2]]
    gg_rep = gc.check_gradgrad(x, v, analytic_hvp, grad_fn)
    assert gg_rep["passed"] is True
    assert gg_rep["max_abs_err"] < 1e-9

    # 5. check_determinism: deterministic vs drifting callback
    det_ok = gc.check_determinism(lambda: [1.25, -2.5, 3.75])
    assert det_ok["bitwise_deterministic"] is True
    assert det_ok["max_drift"] == 0.0
    assert det_ok["non_finite_count"] == 0

    counter = {"n": 0}

    def nondet():
        counter["n"] += 1
        return [1.0 + 1e-5 * counter["n"], 2.0]

    det_bad = gc.check_determinism(nondet)
    assert det_bad["bitwise_deterministic"] is False
    assert det_bad["max_drift"] > 0.0

    # 6. Python exception inside callback propagates cleanly
    with pytest.raises(ZeroDivisionError):
        gc.check_scalar_grad([1.0], [0.0], lambda _x: 1.0 / 0.0)


# ============================================================================
# 3. NormChecker
# ============================================================================


def test_norm_checker_tensor_norms_nan_spike_and_update_ratio():
    nc = NormChecker()

    # 2x2 diagonal matrix diag(3, 4): L2=5, spectral=4, stable_rank=25/16
    m = nc.compute_tensor_norms([3.0, 0.0, 0.0, 4.0], matrix_shape=(2, 2))
    assert m["numel"] == 4
    assert m["l1_norm"] == pytest.approx(7.0, rel=1e-6)
    assert m["l2_norm"] == pytest.approx(5.0, rel=1e-6)
    assert m["linf_norm"] == pytest.approx(4.0, rel=1e-6)
    assert m["spectral_norm"] == pytest.approx(4.0, rel=1e-3)
    assert m["stable_rank"] == pytest.approx(25.0 / 16.0, rel=1e-3)
    assert m["has_non_finite"] is False
    assert m["fp8_e4m3_headroom_db"] > 0.0

    # NaN / Inf detection
    m_nf = nc.compute_tensor_norms([1.0, float("nan"), float("inf"), float("-inf")])
    assert m_nf["nan_count"] == 1
    assert m_nf["pos_inf_count"] == 1
    assert m_nf["neg_inf_count"] == 1
    assert m_nf["has_non_finite"] is True

    # Build calm online Welford baseline for 4 steps
    weights = [1.0, -1.0, 1.0, -1.0]  # L2 = 2.0
    for step in range(4):
        g = [0.01 * (1.0 + 0.05 * step)] * 4
        u = [0.001] * 4  # update/weight = 0.002/2.0 = 1e-3 (healthy)
        rep = nc.observe_step(
            step,
            [
                {
                    "path_id": 10,
                    "layer_name": "block0.linear",
                    "weights": weights,
                    "weight_shape": (2, 2),
                    "grads": g,
                    "updates": u,
                }
            ],
            grad_clip_threshold=1.0,
        )
        assert rep["has_critical"] is False

    # Step 4: sudden gradient spike + excessive update-to-weight ratio (> 0.1 critical)
    rep_spike = nc.observe_step(
        4,
        [
            {
                "path_id": 10,
                "layer_name": "block0.linear",
                "weights": weights,
                "weight_shape": (2, 2),
                "grads": [1.5, 1.5, 1.5, 1.5],  # L2=3.0 (huge z-score + clipped)
                "updates": [0.5, 0.5, 0.5, 0.5],  # L2=1.0 -> ratio=0.5 > 0.1 critical
            }
        ],
        grad_clip_threshold=1.0,
    )
    assert rep_spike["has_critical"] is True
    layer0 = rep_spike["layers"][0]
    assert layer0["clip_saturated"] is True
    assert layer0["grad_norm_z_score"] is not None
    assert layer0["grad_norm_z_score"] > 10.0
    assert layer0["update_to_weight_ratio"] == pytest.approx(0.5, rel=1e-5)
    categories = {f["category"] for f in rep_spike["findings"]}
    assert "grad_norm_spike" in categories
    assert "update_weight_ratio" in categories
    assert "grad_clip_saturation" in categories

    # Step 5: NaN in weights triggers critical non_finite finding
    rep_nan = nc.observe_step(
        5,
        [
            {
                "path_id": 11,
                "layer_name": "block1.nan_layer",
                "weights": [1.0, float("nan"), 0.5, -0.5],
            }
        ],
    )
    assert rep_nan["has_critical"] is True
    assert any("non_finite" in f["category"] for f in rep_nan["findings"])


# ============================================================================
# 4. DiagnosticsSuite (JSON / Markdown / HTML / Jupyter _repr_html_)
# ============================================================================


def test_diagnostics_suite_end_to_end_exports_and_jupyter_repr():
    suite = DiagnosticsSuite(model_name="synop_transformer_mini")
    assert suite.model_name == "synop_transformer_mini"
    assert suite.has_critical is False

    # Observe two healthy layers at step 7
    r0 = suite.observe_layer(
        step=7,
        path_id=0,
        layer_name="attn.qkv",
        weights=[0.5, -0.5, 0.5, 0.5],
        shape=(2, 2),
        grads=[0.02, -0.01, 0.015, 0.02],
        updates=[0.001, -0.001, 0.001, 0.001],
        clip_threshold=1.0,
    )
    assert r0["step"] == 7
    assert r0["has_critical"] is False
    assert r0["weight_norms"]["spectral_norm"] is not None

    r1 = suite.observe_layer(
        step=7,
        path_id=1,
        layer_name="mlp.down",
        weights=[0.4, 0.3, -0.3, 0.4],
        shape=(2, 2),
        grads=[0.018, 0.012, -0.01, 0.015],
        updates=[0.0008, 0.0008, -0.0008, 0.0008],
        clip_threshold=1.0,
    )
    assert r1["has_critical"] is False

    # Record Jacobian spectrum from JacobianLens
    jac_spec = JacobianLens.analyze_exact_matrix([1.0, 0.0, 0.0, 0.8], out_dim=2, in_dim=2)
    suite.record_jacobian(path_id=0, layer_name="attn.qkv", spectrum_dict=jac_spec)

    # Record passing GradCheck from GradientChecker
    gc = GradientChecker(method="richardson4th")
    gc_ok = gc.check_scalar_grad([0.5, -0.3], [1.0, -0.6], lambda z: z[0] ** 2 + z[1] ** 2)
    suite.record_grad_check(path_id=0, name="quad_loss", report_dict=gc_ok)
    assert suite.has_critical is False

    # Export JSON, Markdown, HTML, and Jupyter _repr_html_()
    raw_json = suite.to_json()
    parsed = json.loads(raw_json)
    assert parsed["model_name"] == "synop_transformer_mini"
    assert parsed["step"] == 7
    assert parsed["summary"]["has_critical"] is False
    assert parsed["summary"]["norm_layer_count"] == 2
    assert parsed["summary"]["jacobian_layer_count"] == 1
    assert parsed["summary"]["grad_check_count"] == 1
    assert parsed["summary"]["grad_check_passed_count"] == 1
    assert len(parsed["norm_report"]["flow_ratios"]) == 1

    md = suite.to_markdown()
    assert "# SynOP Diagnostics Report" in md
    assert "synop_transformer_mini" in md
    assert "attn.qkv" in md
    assert "mlp.down" in md
    assert "quad_loss" in md

    html = suite.to_html()
    repr_html = suite._repr_html_()
    assert html == repr_html
    assert "<!DOCTYPE html>" in html
    assert "<svg" in html
    assert "synop_transformer_mini" in html
    assert "attn.qkv" in html
    assert "http://" not in html and "https://" not in html

    # Recording a failing grad_check flips `has_critical` to True
    gc_fail = gc.check_scalar_grad([0.5, -0.3], [9.9, -0.6], lambda z: z[0] ** 2 + z[1] ** 2)
    assert gc_fail["passed"] is False
    suite.record_grad_check(path_id=1, name="broken_op", report_dict=gc_fail)
    assert suite.has_critical is True
    parsed_after = json.loads(suite.to_json())
    assert parsed_after["summary"]["has_critical"] is True
    assert parsed_after["summary"]["critical_count"] >= 1
    assert "DiagnosticsSuite" in repr(synop.inspect.DiagnosticsSuite)


def test_diagnostics_reports_match_typed_dict_contracts():
    """Ensures every Rust-emitted diagnostics dict matches its Python TypedDict schema exactly."""
    spec = JacobianLens.analyze_exact_matrix([3.0, 0.0, 4.0, 0.0, 0.0, 2.0], out_dim=3, in_dim=2)
    assert set(spec.keys()) == synop.inspect.JacobianSpectrumReport.__required_keys__

    sens = JacobianLens.sensitivity_from_matrix([1.0, 0.0, 0.0, 2.0], out_dim=2, in_dim=2, top_k=2)
    assert set(sens.keys()) == synop.inspect.SensitivityMapReport.__required_keys__

    gc = GradientChecker()
    g_rep = gc.check_scalar_grad([1.0, -0.5], [2.0, -1.0], lambda x: x[0] ** 2 + x[1] ** 2)
    assert set(g_rep.keys()) == synop.inspect.GradientCheckReport.__required_keys__

    adj = gc.check_adjoint_vjp_jvp(2, 2, lambda v: [2.0 * v[0], 3.0 * v[1]], lambda u: [2.0 * u[0], 3.0 * u[1]])
    assert set(adj.keys()) == synop.inspect.AdjointCheckReport.__required_keys__

    hsym = gc.check_hessian_symmetry(2, lambda v: [2.0 * v[0], 4.0 * v[1]])
    assert set(hsym.keys()) == synop.inspect.HessianSymmetryReport.__required_keys__

    det = gc.check_determinism(lambda: [1.0, 2.0])
    assert set(det.keys()) == synop.inspect.DeterminismCheckReport.__required_keys__

    nc = NormChecker()
    n_rep = nc.observe_step(
        1,
        [
            {"path_id": 0, "layer_name": "l0", "weights": [1.0, 2.0], "grads": [0.1, 0.2]},
            {"path_id": 1, "layer_name": "l1", "weights": [0.5, 1.5], "grads": [0.05, 0.1]},
        ],
    )
    assert set(n_rep.keys()) == synop.inspect.NormCheckReport.__required_keys__
    assert set(n_rep["layers"][0].keys()) == synop.inspect.LayerNormHealth.__required_keys__
    assert set(n_rep["layers"][0]["weight_norms"].keys()) == synop.inspect.TensorNormMetrics.__required_keys__
    assert set(n_rep["flow_ratios"][0].keys()) == synop.inspect.LayerFlowRatio.__required_keys__
