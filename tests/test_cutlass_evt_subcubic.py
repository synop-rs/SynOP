"""Comprehensive Zero-NumPy end-to-end tests for SynOP's native CuTe XOR swizzle,
composable EVT GEMM, SubCubic-LLM (`arXiv:2612.40290`) Strassen-Winograd matmul /
fused SwiGLU operators, and Serving dyadic eviction ordering.
"""

from __future__ import annotations

import math
import sys

import pytest

# Strictly enforce zero-NumPy / zero-PyTorch / zero-SciPy execution before importing synop.
sys.modules["numpy"] = None  # type: ignore[assignment]
sys.modules["torch"] = None  # type: ignore[assignment]
sys.modules["scipy"] = None  # type: ignore[assignment]

from synop import Tensor, _core, compute, serve


def _det_values(count: int, seed: float = 0.0, scale: float = 0.6) -> list[float]:
    return [scale * math.sin(0.37 * (i + 1) + 1.19 * seed + 0.05 * (i % 11)) for i in range(count)]


def _lcg_values(count: int, seed: int, scale: float = 1.0) -> list[float]:
    mask64 = (1 << 64) - 1
    s = (seed * 6364136223846793005 + 1) & mask64
    out: list[float] = []
    denom = float(1 << 31)
    for _ in range(count):
        s = (s * 6364136223846793005 + 1442695040888963407) & mask64
        u = float(s >> 33) / denom
        out.append((u - 0.5) * 2.0 * scale)
    return out


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _gelu_tanh(x: float) -> float:
    inner = 0.7978845608 * (x + 0.044715 * x * x * x)
    return 0.5 * x * (1.0 + math.tanh(inner))


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


# ---------------------------------------------------------------------------
# 1. CuTe XOR SMEM Swizzle (`synop.compute.cute_swizzle_offset`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("b_bits", "m_base", "s_shift"),
    [
        (0, 0, 0),  # identity
        (3, 3, 3),  # CUTLASS 128B F16/BF16 bank-conflict-free preset
        (3, 4, 3),  # CUTLASS 128B FP8 bank-conflict-free preset
        (3, 2, 3),  # CUTLASS 128B F32 bank-conflict-free preset
        (2, 1, 4),  # general s_shift > b_bits
    ],
)
def test_cute_swizzle_offset_exact_formula_involution_and_bijection(
    b_bits: int, m_base: int, s_shift: int
) -> None:
    mask = (1 << b_bits) - 1
    span = 1 << (m_base + s_shift + b_bits) if b_bits > 0 else 64
    check_n = min(span, 512)

    seen: set[int] = set()
    for off in range(check_n):
        got = compute.cute_swizzle_offset(b_bits, m_base, s_shift, off)
        expected = off if b_bits == 0 else off ^ (((off >> (m_base + s_shift)) & mask) << m_base)
        assert got == expected
        # Exact involution: Swizzle(Swizzle(x)) == x
        assert compute.cute_swizzle_offset(b_bits, m_base, s_shift, got) == off
        seen.add(got)

    assert len(seen) == check_n

    # Verify non-trivial swizzling actually permutes rows for 128B presets
    if b_bits > 0:
        row_stride = 1 << (m_base + s_shift)
        row_1_swizzled = compute.cute_swizzle_offset(b_bits, m_base, s_shift, row_stride)
        assert row_1_swizzled != row_stride


def test_cute_swizzle_offset_validation_guards() -> None:
    # s_shift < b_bits breaks involution and must raise ValueError
    with pytest.raises(ValueError):
        compute.cute_swizzle_offset(3, 3, 2, 0)
    # m_base + s_shift + b_bits > 64 must raise ValueError
    with pytest.raises(ValueError):
        compute.cute_swizzle_offset(32, 32, 32, 0)


# ---------------------------------------------------------------------------
# 2. Composable EVT GEMM (`synop.compute.evt_matmul`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("transpose_b", [False, True])
@pytest.mark.parametrize("activation", ["none", "relu", "gelu", "silu"])
def test_evt_matmul_residual_bias_alpha_beta_activations_and_bf16(
    transpose_b: bool, activation: str
) -> None:
    m, k, n = 13, 17, 11
    a_vals = _det_values(m * k, seed=1.0, scale=0.5)
    b_vals = _det_values(k * n, seed=2.0, scale=0.5)
    res_vals = _det_values(m * n, seed=3.0, scale=0.4)
    bias_vals = _det_values(n, seed=4.0, scale=0.25)

    a = Tensor.from_list(a_vals, [m, k])
    b_shape = [n, k] if transpose_b else [k, n]
    b = Tensor.from_list(b_vals, b_shape)
    res = Tensor.from_list(res_vals, [m, n])
    bias = Tensor.from_list(bias_vals, [n])

    alpha, beta = 0.75, 1.25
    out = compute.evt_matmul(
        a,
        b,
        transpose_b=transpose_b,
        bias=bias,
        residual=res,
        alpha=alpha,
        beta=beta,
        activation=activation,
        round_bf16=False,
    )
    assert out.shape == [m, n]

    mm = compute.matmul(a, b, transpose_b=transpose_b).tolist()
    act_fn = {
        "none": lambda x: x,
        "relu": lambda x: max(x, 0.0),
        "gelu": _gelu_tanh,
        "silu": _silu,
    }[activation]

    want = [
        act_fn(alpha * mm[r * n + c] + beta * res_vals[r * n + c] + bias_vals[c])
        for r in range(m)
        for c in range(n)
    ]
    assert out.tolist() == pytest.approx(want, abs=1e-5)

    # Verify round_bf16 matches exact BF16 round-to-nearest-even
    out_bf16 = compute.evt_matmul(
        a,
        b,
        transpose_b=transpose_b,
        bias=bias,
        residual=res,
        alpha=alpha,
        beta=beta,
        activation=activation,
        round_bf16=True,
    )
    ref_bf16 = compute.cast_bf16_to_f32(compute.cast_f32_to_bf16(out)).tolist()
    assert out_bf16.tolist() == pytest.approx(ref_bf16, abs=1e-6)


def test_evt_matmul_alpha_scaling_without_residual() -> None:
    m, k, n = 9, 11, 7
    a = Tensor.from_list(_det_values(m * k, seed=10.0, scale=0.6), [m, k])
    b = Tensor.from_list(_det_values(k * n, seed=11.0, scale=0.6), [k, n])

    out = compute.evt_matmul(a, b, alpha=2.25, activation="relu")
    mm = compute.matmul(a, b).tolist()
    want = [max(2.25 * v, 0.0) for v in mm]
    assert out.shape == [m, n]
    assert out.tolist() == pytest.approx(want, abs=1e-5)


@pytest.mark.parametrize("transpose_b", [False, True])
def test_evt_matmul_swiglu_interleaved_bias_residual_and_bf16(transpose_b: bool) -> None:
    m, k, d_ff = 11, 15, 9
    raw_n = 2 * d_ff
    a = Tensor.from_list(_det_values(m * k, seed=20.0, scale=0.5), [m, k])
    b_shape = [raw_n, k] if transpose_b else [k, raw_n]
    b = Tensor.from_list(_det_values(k * raw_n, seed=21.0, scale=0.5), b_shape)

    # Plain SwiGluInterleaved
    out = compute.evt_matmul(a, b, transpose_b=transpose_b, activation="swiglu_interleaved")
    assert out.shape == [m, d_ff]

    mm = compute.matmul(a, b, transpose_b=transpose_b).tolist()
    want = [
        _silu(mm[r * raw_n + 2 * j + 1]) * mm[r * raw_n + 2 * j]
        for r in range(m)
        for j in range(d_ff)
    ]
    assert out.tolist() == pytest.approx(want, abs=1e-5)

    # Pre-SwiGLU bias [2*D_ff]
    pre_bias_vals = _det_values(raw_n, seed=22.0, scale=0.3)
    out_pre_b = compute.evt_matmul(
        a,
        b,
        transpose_b=transpose_b,
        bias=Tensor.from_list(pre_bias_vals, [raw_n]),
        activation="swiglu_interleaved",
    )
    want_pre_b = [
        _silu(mm[r * raw_n + 2 * j + 1] + pre_bias_vals[2 * j + 1])
        * (mm[r * raw_n + 2 * j] + pre_bias_vals[2 * j])
        for r in range(m)
        for j in range(d_ff)
    ]
    assert out_pre_b.tolist() == pytest.approx(want_pre_b, abs=1e-5)

    # Pre-SwiGLU residual [M, 2*D_ff] + pre-SwiGLU bias [2*D_ff]
    pre_res_vals = _det_values(m * raw_n, seed=25.0, scale=0.3)
    out_pre_rb = compute.evt_matmul(
        a,
        b,
        transpose_b=transpose_b,
        bias=Tensor.from_list(pre_bias_vals, [raw_n]),
        residual=Tensor.from_list(pre_res_vals, [m, raw_n]),
        alpha=0.9,
        beta=0.6,
        activation="swiglu_interleaved",
    )
    want_pre_rb = [
        _silu(
            0.9 * mm[r * raw_n + 2 * j + 1]
            + 0.6 * pre_res_vals[r * raw_n + 2 * j + 1]
            + pre_bias_vals[2 * j + 1]
        )
        * (
            0.9 * mm[r * raw_n + 2 * j]
            + 0.6 * pre_res_vals[r * raw_n + 2 * j]
            + pre_bias_vals[2 * j]
        )
        for r in range(m)
        for j in range(d_ff)
    ]
    assert out_pre_rb.tolist() == pytest.approx(want_pre_rb, abs=1e-5)

    # Post-SwiGLU residual [M, D_ff] + post-SwiGLU bias [D_ff] + round_bf16
    post_res_vals = _det_values(m * d_ff, seed=23.0, scale=0.4)
    post_bias_vals = _det_values(d_ff, seed=24.0, scale=0.2)
    out_post = compute.evt_matmul(
        a,
        b,
        transpose_b=transpose_b,
        bias=Tensor.from_list(post_bias_vals, [d_ff]),
        residual=Tensor.from_list(post_res_vals, [m, d_ff]),
        alpha=0.8,
        beta=0.5,
        activation="swiglu_interleaved",
        round_bf16=False,
    )
    want_post = [
        0.8 * want[r * d_ff + j] + 0.5 * post_res_vals[r * d_ff + j] + post_bias_vals[j]
        for r in range(m)
        for j in range(d_ff)
    ]
    assert out_post.tolist() == pytest.approx(want_post, abs=1e-5)

    out_post_bf16 = compute.evt_matmul(
        a,
        b,
        transpose_b=transpose_b,
        bias=Tensor.from_list(post_bias_vals, [d_ff]),
        residual=Tensor.from_list(post_res_vals, [m, d_ff]),
        alpha=0.8,
        beta=0.5,
        activation="swiglu_interleaved",
        round_bf16=True,
    )
    ref_post_bf16 = compute.cast_bf16_to_f32(compute.cast_f32_to_bf16(out_post)).tolist()
    assert out_post_bf16.tolist() == pytest.approx(ref_post_bf16, abs=1e-6)


def test_evt_matmul_validation_guards() -> None:
    a = Tensor.from_list(_det_values(4 * 6, seed=30.0), [4, 6])
    b_even = Tensor.from_list(_det_values(6 * 8, seed=31.0), [6, 8])
    b_odd = Tensor.from_list(_det_values(6 * 7, seed=32.0), [6, 7])
    b_bad_k = Tensor.from_list(_det_values(5 * 8, seed=33.0), [5, 8])

    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_even, activation="unknown_act")
    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_even, alpha=float("nan"))
    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_even, beta=float("inf"))
    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_odd, activation="swiglu_interleaved")
    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_bad_k)
    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_even, bias=Tensor.from_list([0.0] * 5, [5]))
    with pytest.raises(ValueError):
        compute.evt_matmul(a, b_even, residual=Tensor.from_list([0.0] * (4 * 5), [4, 5]))


# ---------------------------------------------------------------------------
# 3. SubCubic-LLM Plan Selection (`synop.compute.subcubic_select_plan`)
# ---------------------------------------------------------------------------


def test_subcubic_select_plan_thresholds_overrides_and_validation() -> None:
    # Default thresholds: cubic_cutoff_min_dim=2048, sw2_min_dim=8192
    p_cubic = compute.subcubic_select_plan(1024, 4096, 4096)
    assert p_cubic["m"] == 1024 and p_cubic["n"] == 4096 and p_cubic["k"] == 4096
    assert p_cubic["recursion"] == "cubic"
    assert p_cubic["theoretical_flop_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert p_cubic["sub_gemm_count"] == 1
    assert p_cubic["k1_count"] == 0 and p_cubic["k4_count"] == 0
    assert p_cubic["precision"] == "fp32"
    assert p_cubic["preserves_bf16_output"] is False
    assert p_cubic["enable_permutation"] is True
    assert isinstance(p_cubic["mainloop_schedule"], str) and len(p_cubic["mainloop_schedule"]) > 0

    p_sw1 = compute.subcubic_select_plan(2048, 4096, 2048)
    assert p_sw1["recursion"] == "sw1"
    assert p_sw1["theoretical_flop_ratio"] == pytest.approx(7.0 / 8.0, abs=1e-12)
    assert p_sw1["sub_gemm_count"] == 7
    assert p_sw1["k1_count"] == 1 and p_sw1["k4_count"] == 6

    p_sw2 = compute.subcubic_select_plan(8192, 8192, 8192, precision="fp8_e4m3_bf16_out", enable_permutation=False)
    assert p_sw2["recursion"] == "sw2"
    assert p_sw2["theoretical_flop_ratio"] == pytest.approx(49.0 / 64.0, abs=1e-12)
    assert p_sw2["sub_gemm_count"] == 49
    assert p_sw2["k1_count"] == 8 and p_sw2["k4_count"] == 48
    assert p_sw2["precision"] == "fp8_e4m3_bf16_out"
    assert p_sw2["preserves_bf16_output"] is True
    assert p_sw2["enable_permutation"] is False

    # Explicit overrides via str and int
    assert compute.subcubic_select_plan(16, 16, 16, recursion="sw1")["recursion"] == "sw1"
    assert compute.subcubic_select_plan(16, 16, 16, recursion=2)["recursion"] == "sw2"
    assert compute.subcubic_select_plan(16384, 16384, 16384, recursion="cubic")["recursion"] == "cubic"
    assert compute.subcubic_select_plan(16384, 16384, 16384, recursion=0)["recursion"] == "cubic"

    # Precision aliases
    assert compute.subcubic_select_plan(32, 32, 32, precision="bf16")["preserves_bf16_output"] is True
    assert compute.subcubic_select_plan(32, 32, 32, precision="fp8")["precision"] == "fp8_e4m3_bf16_out"
    assert compute.subcubic_select_plan(32, 32, 32, precision="fp4")["precision"] == "fp4_e2m1_bf16_out"

    # Validation guards
    with pytest.raises(ValueError):
        compute.subcubic_select_plan(0, 64, 64)
    with pytest.raises(ValueError):
        compute.subcubic_select_plan(64, 64, 64, recursion="sw3")
    with pytest.raises(ValueError):
        compute.subcubic_select_plan(64, 64, 64, recursion=3)
    with pytest.raises(ValueError):
        compute.subcubic_select_plan(64, 64, 64, recursion=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        compute.subcubic_select_plan(64, 64, 64, precision="int2")


# ---------------------------------------------------------------------------
# 4. SubCubic-LLM GEMM (`synop.compute.subcubic_matmul`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("m", "k", "n", "recursion"),
    [
        (16, 16, 16, "cubic"),
        (16, 16, 16, "sw1"),
        (17, 13, 19, "sw1"),
        (32, 32, 32, "sw2"),
        (35, 29, 33, "sw2"),
    ],
)
@pytest.mark.parametrize("enable_permutation", [False, True])
def test_subcubic_matmul_fp32_exact_parity(
    m: int, k: int, n: int, recursion: str, enable_permutation: bool
) -> None:
    a = Tensor.from_list(_det_values(m * k, seed=40.0 + m, scale=0.75), [m, k])
    b = Tensor.from_list(_det_values(k * n, seed=50.0 + n, scale=0.75), [k, n])

    want = compute.matmul(a, b).tolist()
    got = compute.subcubic_matmul(
        a,
        b,
        recursion=recursion,
        precision="fp32",
        enable_permutation=enable_permutation,
    )
    assert got.shape == [m, n]
    assert _max_abs_diff(got.tolist(), want) < 1e-4

    # Identical seed yields bit-reproducible output
    got_repeat = compute.subcubic_matmul(
        a,
        b,
        recursion=recursion,
        precision="fp32",
        enable_permutation=enable_permutation,
        seed=0x5B0C_0B1C_CAFE_BABE,
    )
    assert got_repeat.tolist() == got.tolist()


def test_subcubic_matmul_low_precision_and_outlier_permutation_error_control() -> None:
    m, k, n = 32, 32, 32
    act_scale = 1.0 / math.sqrt(k)
    weight_scale = 0.06
    a_norm = Tensor.from_list(_lcg_values(m * k, seed=601, scale=act_scale), [m, k])
    b_norm = Tensor.from_list(_lcg_values(k * n, seed=602, scale=weight_scale), [k, n])
    ref_norm = compute.matmul(a_norm, b_norm).tolist()

    for prec, max_tol in [("bf16", 1e-2), ("fp8", 1e-2), ("fp4", 5e-2)]:
        out = compute.subcubic_matmul(
            a_norm,
            b_norm,
            recursion="sw1",
            precision=prec,
            enable_permutation=True,
        )
        vals = out.tolist()
        assert all(math.isfinite(v) for v in vals)
        assert _max_abs_diff(vals, ref_norm) < max_tol

    # Heavy-tailed outliers concentrated in Q00: energy-balanced permutation strictly reduces
    # non-outlier bottom-right C11 cancellation error in BF16 and FP8.
    av_h = _lcg_values(m * k, seed=701, scale=0.05)
    bv_h = _lcg_values(k * n, seed=702, scale=0.05)
    for r in range(m // 2):
        for c in range(k // 2):
            av_h[r * k + c] *= 120.0
    for r in range(k // 2):
        for c in range(n // 2):
            bv_h[r * n + c] *= 120.0

    a_h = Tensor.from_list(av_h, [m, k])
    b_h = Tensor.from_list(bv_h, [k, n])
    ref_h = compute.matmul(a_h, b_h).tolist()

    def _c11_max_err(cand: list[float]) -> float:
        return max(
            abs(cand[r * n + c] - ref_h[r * n + c])
            for r in range(m // 2, m)
            for c in range(n // 2, n)
        )

    for prec in ("bf16", "fp8_e4m3_bf16_out"):
        err_noperm = _c11_max_err(
            compute.subcubic_matmul(a_h, b_h, recursion="sw1", precision=prec, enable_permutation=False).tolist()
        )
        err_perm = _c11_max_err(
            compute.subcubic_matmul(a_h, b_h, recursion="sw1", precision=prec, enable_permutation=True).tolist()
        )
        assert err_perm < err_noperm


def test_subcubic_matmul_auto_cutoff_and_validation() -> None:
    a = Tensor.from_list(_det_values(16 * 16, seed=81.0, scale=0.5), [16, 16])
    b = Tensor.from_list(_det_values(16 * 16, seed=82.0, scale=0.5), [16, 16])
    want = compute.matmul(a, b).tolist()

    # Auto-selecting SW1 via custom cubic_cutoff_min_dim=8
    out_auto = compute.subcubic_matmul(a, b, cubic_cutoff_min_dim=8, sw2_min_dim=64)
    assert _max_abs_diff(out_auto.tolist(), want) < 1e-4

    with pytest.raises(ValueError):
        compute.subcubic_matmul(a, Tensor.from_list([0.0] * (12 * 16), [12, 16]))
    with pytest.raises(ValueError):
        compute.subcubic_matmul(Tensor.from_list([0.0] * 16, [16]), b)


# ---------------------------------------------------------------------------
# 5. SubCubic-LLM Fused SwiGLU (`synop.compute.subcubic_matmul_swiglu_fused`)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("m", "k", "d_ff"),
    [
        (16, 16, 12),
        (17, 15, 11),
        (32, 24, 18),
    ],
)
@pytest.mark.parametrize("recursion", ["cubic", "sw1", "sw2"])
@pytest.mark.parametrize("enable_permutation", [False, True])
def test_subcubic_matmul_swiglu_fused_exact_parity(
    m: int, k: int, d_ff: int, recursion: str, enable_permutation: bool
) -> None:
    x = Tensor.from_list(_det_values(m * k, seed=91.0 + m, scale=0.5), [m, k])
    w_up = Tensor.from_list(_det_values(k * d_ff, seed=92.0 + d_ff, scale=0.5), [k, d_ff])
    w_gate = Tensor.from_list(_det_values(k * d_ff, seed=93.0 + k, scale=0.5), [k, d_ff])

    up = compute.matmul(x, w_up)
    gate = compute.matmul(x, w_gate)
    want = compute.swiglu(gate, up).tolist()

    got = compute.subcubic_matmul_swiglu_fused(
        x,
        w_up,
        w_gate,
        recursion=recursion,
        precision="fp32",
        enable_permutation=enable_permutation,
    )
    assert got.shape == [m, d_ff]
    assert _max_abs_diff(got.tolist(), want) < 1e-4


def test_subcubic_matmul_swiglu_fused_low_precision_and_validation() -> None:
    m, k, d_ff = 16, 16, 12
    x = Tensor.from_list(_det_values(m * k, seed=101.0, scale=0.25), [m, k])
    w_up = Tensor.from_list(_det_values(k * d_ff, seed=102.0, scale=0.25), [k, d_ff])
    w_gate = Tensor.from_list(_det_values(k * d_ff, seed=103.0, scale=0.25), [k, d_ff])

    want = compute.swiglu(compute.matmul(x, w_gate), compute.matmul(x, w_up)).tolist()
    for prec in ("bf16", "fp8_e4m3_bf16_out"):
        got = compute.subcubic_matmul_swiglu_fused(
            x, w_up, w_gate, recursion="sw1", precision=prec, enable_permutation=True
        )
        assert got.shape == [m, d_ff]
        vals = got.tolist()
        assert all(math.isfinite(v) for v in vals)
        assert _max_abs_diff(vals, want) < 2e-2

    # Validation guards
    with pytest.raises(ValueError):
        compute.subcubic_matmul_swiglu_fused(x, w_up, Tensor.from_list([0.0] * (k * (d_ff + 1)), [k, d_ff + 1]))
    with pytest.raises(ValueError):
        compute.subcubic_matmul_swiglu_fused(Tensor.from_list([0.0] * (m * (k - 1)), [m, k - 1]), w_up, w_gate)


# ---------------------------------------------------------------------------
# 6. Serving Dyadic Eviction Order (`synop.serve.subcubic_dyadic_eviction_order`)
# ---------------------------------------------------------------------------


def test_subcubic_dyadic_eviction_order_exact_sequences_and_invariants() -> None:
    assert serve.subcubic_dyadic_eviction_order(0) == []
    assert serve.subcubic_dyadic_eviction_order(1) == [0]
    assert serve.subcubic_dyadic_eviction_order(2) == [1, 0]
    assert serve.subcubic_dyadic_eviction_order(8) == [4, 2, 6, 1, 3, 5, 7, 0]

    for num_groups in (3, 5, 7, 12, 16, 31, 32, 64):
        order = serve.subcubic_dyadic_eviction_order(num_groups)
        assert len(order) == num_groups
        assert sorted(order) == list(range(num_groups))
        assert order[0] == num_groups // 2
        if num_groups >= 4:
            # Second and third evicted groups partition the left and right halves around midpoint
            assert order[1] < order[0] < order[2]


# ---------------------------------------------------------------------------
# 7. Public Surface, `_core` Parity & Zero-NumPy Runtime Isolation
# ---------------------------------------------------------------------------


def test_public_surface_core_parity_and_zero_numpy_runtime() -> None:
    compute_apis = (
        "cute_swizzle_offset",
        "evt_matmul",
        "subcubic_select_plan",
        "subcubic_matmul",
        "subcubic_matmul_swiglu_fused",
    )
    for name in compute_apis:
        assert hasattr(compute, name)
        assert name in compute.__all__
        assert hasattr(_core.compute, name)

    assert hasattr(serve, "subcubic_dyadic_eviction_order")
    assert "subcubic_dyadic_eviction_order" in serve.__all__
    assert hasattr(_core.serve, "subcubic_dyadic_eviction_order")

    # Zero external numeric stack imported at runtime
    assert sys.modules.get("numpy") is None
    assert sys.modules.get("torch") is None
    assert sys.modules.get("scipy") is None
