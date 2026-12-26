"""Zero-NumPy quickstart for SynOP's native CUTLASS 3.x (CuTe + PVT/EVT) & SubCubic-LLM (arXiv:2612.40290).

Exercises all 6 polyglot-exposed entrypoints without importing NumPy, PyTorch, or SciPy:
  1. synop.compute.cute_swizzle_offset         (exact involution Swizzle(B, M, S))
  2. synop.compute.evt_matmul                  (fused bias + residual linear-comb + SiLU epilogue)
  3. synop.compute.subcubic_select_plan        (Cubic vs SW-Level 1 vs SW-Level 2 roofline selection)
  4. synop.compute.subcubic_matmul             (SW-Level 1/2 FP32 exactness + BF16/FP8 outlier permutation)
  5. synop.compute.subcubic_matmul_swiglu_fused (column-interleaved SwiGLU EVT fusion)
  6. synop.serve.subcubic_dyadic_eviction_order (BFS binary-partition midpoint eviction permutation)
"""

from __future__ import annotations

import math
import sys

# Strictly prove zero NumPy dependency.
sys.modules["numpy"] = None  # type: ignore[assignment]

import synop
from synop import compute, serve


def _ref_matmul(a: list[float], b: list[float], m: int, k: int, n: int) -> list[float]:
    out = [0.0] * (m * n)
    for i in range(m):
        ai = i * k
        oi = i * n
        for p in range(k):
            av = a[ai + p]
            bp = p * n
            for j in range(n):
                out[oi + j] += av * b[bp + j]
    return out


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _max_abs_err(xs: list[float], ys: list[float]) -> float:
    return max(abs(x - y) for x, y in zip(xs, ys))


def _cosine_sim(xs: list[float], ys: list[float]) -> float:
    dot = sum(x * y for x, y in zip(xs, ys))
    nx = math.sqrt(sum(x * x for x in xs))
    ny = math.sqrt(sum(y * y for y in ys))
    return dot / (nx * ny) if nx > 0.0 and ny > 0.0 else 0.0


def main() -> None:
    # 1. CuTe SwizzleAtom<3, 3, 3> bank-conflict-free SMEM involution
    swizzled = [compute.cute_swizzle_offset(3, 3, 3, off) for off in range(128)]
    restored = [compute.cute_swizzle_offset(3, 3, 3, off) for off in swizzled]
    assert restored == list(range(128)), "SwizzleAtom<3,3,3> must be an exact involution"
    assert len(set(swizzled)) == 128, "SwizzleAtom<3,3,3> must be a bijection on [0, 128)"
    print(f"[1/6] CuTe Swizzle<3,3,3>: offset 64 -> {swizzled[64]} -> {restored[64]} (exact 128-elem bijection)")

    # 2. Composable EVT Matmul: SiLU(0.75 * (A @ B) + 1.25 * residual + bias)
    m, k, n = 8, 12, 8
    a_vals = [math.sin(0.37 * idx + 0.1) * 0.6 for idx in range(m * k)]
    b_vals = [math.cos(0.29 * idx - 0.2) * 0.5 for idx in range(k * n)]
    bias_vals = [0.05 * (j - 3.5) for j in range(n)]
    res_vals = [math.sin(0.19 * idx) * 0.25 for idx in range(m * n)]

    a_t = synop.Tensor.from_list(a_vals, [m, k])
    b_t = synop.Tensor.from_list(b_vals, [k, n])
    bias_t = synop.Tensor.from_list(bias_vals, [n])
    res_t = synop.Tensor.from_list(res_vals, [m, n])

    evt_out = compute.evt_matmul(
        a_t,
        b_t,
        transpose_b=False,
        bias=bias_t,
        residual=res_t,
        alpha=0.75,
        beta=1.25,
        activation="silu",
        round_bf16=False,
    )
    mm_ref = _ref_matmul(a_vals, b_vals, m, k, n)
    evt_ref = [
        _silu(0.75 * mm_ref[i * n + j] + 1.25 * res_vals[i * n + j] + bias_vals[j])
        for i in range(m)
        for j in range(n)
    ]
    evt_err = _max_abs_err(evt_out.tolist(), evt_ref)
    assert evt_err < 1e-5, f"EVT matmul error too large: {evt_err}"
    print(f"[2/6] EVT Matmul (bias + residual + SiLU): shape={evt_out.shape}, max_abs_err={evt_err:.2e}")

    # 3. SubCubic-LLM roofline plan selection (Cubic -> SW1 -> SW2)
    p_cubic = compute.subcubic_select_plan(64, 512, 512, cubic_cutoff_min_dim=256, sw2_min_dim=2048)
    p_sw1 = compute.subcubic_select_plan(
        1024, 1024, 1024, precision="fp8_e4m3_bf16_out", cubic_cutoff_min_dim=256, sw2_min_dim=2048
    )
    p_sw2 = compute.subcubic_select_plan(
        2048, 2048, 2048, precision="fp4_e2m1_bf16_out", cubic_cutoff_min_dim=256, sw2_min_dim=2048
    )
    assert p_cubic["recursion"] == "cubic" and p_cubic["sub_gemm_count"] == 1
    assert p_sw1["recursion"] == "sw1" and p_sw1["sub_gemm_count"] == 7 and p_sw1["k1_count"] == 1 and p_sw1["k4_count"] == 6
    assert p_sw1["preserves_bf16_output"] is True
    assert p_sw2["recursion"] == "sw2" and p_sw2["sub_gemm_count"] == 49 and p_sw2["k1_count"] == 8 and p_sw2["k4_count"] == 48
    print(
        f"[3/6] SubCubic Plans: "
        f"64->cubic({p_cubic['theoretical_flop_ratio']:.3f}) | "
        f"1024->sw1(ratio={p_sw1['theoretical_flop_ratio']:.3f}, K1={p_sw1['k1_count']}, K4={p_sw1['k4_count']}, bf16_out={p_sw1['preserves_bf16_output']}) | "
        f"2048->sw2(ratio={p_sw2['theoretical_flop_ratio']:.6f}, sub_gemms={p_sw2['sub_gemm_count']})"
    )

    # 4. SubCubic Strassen-Winograd GEMM (SW-Level 1 & SW-Level 2 FP32 + outlier-balanced FP8/BF16)
    sw1_out = compute.subcubic_matmul(a_t, b_t, recursion="sw1", precision="fp32", enable_permutation=True)
    sw2_out = compute.subcubic_matmul(a_t, b_t, recursion="sw2", precision="fp32", enable_permutation=True)
    sw1_err = _max_abs_err(sw1_out.tolist(), mm_ref)
    sw2_err = _max_abs_err(sw2_out.tolist(), mm_ref)
    assert sw1_err < 1e-4 and sw2_err < 1e-4

    # Inject structured LLM-like activation outlier channel and compare FP8 with BF16 output preservation
    a_outlier = list(a_vals)
    for row in range(m):
        a_outlier[row * k + 0] = 18.0 if (row % 2 == 0) else -18.0
    a_out_t = synop.Tensor.from_list(a_outlier, [m, k])
    ref_outlier = _ref_matmul(a_outlier, b_vals, m, k, n)
    fp8_perm = compute.subcubic_matmul(
        a_out_t, b_t, recursion="sw1", precision="fp8_e4m3_bf16_out", enable_permutation=True, seed=7
    )
    cos_fp8 = _cosine_sim(fp8_perm.tolist(), ref_outlier)
    assert cos_fp8 > 0.99, f"Expected high cosine similarity under balanced permutation, got {cos_fp8}"
    print(
        f"[4/6] SubCubic Matmul: SW1_err={sw1_err:.2e}, SW2_err={sw2_err:.2e}, "
        f"outlier FP8->BF16_out cosine_sim={cos_fp8:.6f}"
    )

    # 5. Column-Interleaved Fused SwiGLU SubCubic GEMM: SiLU(X @ W_gate) * (X @ W_up)
    d_ff = 8
    w_up_vals = [math.sin(0.23 * idx + 0.4) * 0.45 for idx in range(k * d_ff)]
    w_gate_vals = [math.cos(0.31 * idx - 0.1) * 0.45 for idx in range(k * d_ff)]
    w_up_t = synop.Tensor.from_list(w_up_vals, [k, d_ff])
    w_gate_t = synop.Tensor.from_list(w_gate_vals, [k, d_ff])

    fused_swiglu = compute.subcubic_matmul_swiglu_fused(
        a_t, w_up_t, w_gate_t, recursion="sw1", precision="fp32", enable_permutation=True
    )
    ref_up = _ref_matmul(a_vals, w_up_vals, m, k, d_ff)
    ref_gate = _ref_matmul(a_vals, w_gate_vals, m, k, d_ff)
    ref_swiglu = [_silu(g) * u for g, u in zip(ref_gate, ref_up)]
    swiglu_err = _max_abs_err(fused_swiglu.tolist(), ref_swiglu)
    assert swiglu_err < 1e-4, f"Fused SwiGLU error too large: {swiglu_err}"
    print(f"[5/6] SubCubic Fused SwiGLU: shape={fused_swiglu.shape}, max_abs_err={swiglu_err:.2e}")

    # 6. L5 Dyadic Weight Input-Sum (Iw) Eviction Order
    order_8 = serve.subcubic_dyadic_eviction_order(8)
    order_16 = serve.subcubic_dyadic_eviction_order(16)
    assert order_8 == [4, 2, 6, 1, 3, 5, 7, 0]
    assert sorted(order_16) == list(range(16)) and order_16[0] == 8
    print(f"[6/6] Dyadic Eviction Order: G=8 -> {order_8} | G=16 -> {order_16}")
    print("OK: All 6 CUTLASS 3.x (CuTe + EVT) & SubCubic-LLM checks passed with 0 NumPy.")


if __name__ == "__main__":
    main()
