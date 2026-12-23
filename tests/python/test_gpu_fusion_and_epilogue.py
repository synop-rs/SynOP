"""Tests for `matmul_epilogue` (CPU + cuBLASLt CUDA) and `GraphExecutor` JIT / CUDA Graph."""

from __future__ import annotations

import math

import pytest

import synop
from synop import DType, compute, functional
from synop.graph import GraphExecutor, GraphTracer


def _gelu_tanh(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x * x * x)))


def _silu(x: float) -> float:
    return x / (1.0 + math.exp(-x))


def _ref_matmul_epilogue(
    a_vals: list[float],
    b_vals: list[float],
    m: int,
    k: int,
    n: int,
    transpose_b: bool,
    bias_vals: list[float] | None,
    epilogue: str,
) -> list[float]:
    out: list[float] = []
    for i in range(m):
        for j in range(n):
            acc = 0.0
            for p in range(k):
                av = a_vals[i * k + p]
                bv = b_vals[j * k + p] if transpose_b else b_vals[p * n + j]
                acc += av * bv
            if bias_vals is not None:
                acc += bias_vals[j]
            if epilogue == "relu":
                acc = max(0.0, acc)
            elif epilogue == "gelu":
                acc = _gelu_tanh(acc)
            out.append(acc)
    return out


def _cuda_available() -> bool:
    try:
        tr = GraphTracer()
        x = tr.input([4], DType.from_name("f32"))
        y = tr.relu(x)
        g = tr.finish([y])
        GraphExecutor.compile(g, optimize=True, jit=False, device="cuda")
        return True
    except RuntimeError:
        return False


@pytest.mark.parametrize("epilogue", ["none", "relu", "gelu"])
@pytest.mark.parametrize("with_bias", [False, True])
@pytest.mark.parametrize("transpose_b", [False, True])
def test_compute_matmul_epilogue_cpu(epilogue: str, with_bias: bool, transpose_b: bool) -> None:
    m, k, n = 3, 4, 2
    a_vals = [float(((i * 7 + 3) % 11) - 5) * 0.25 for i in range(m * k)]
    b_vals = [float(((i * 5 + 1) % 9) - 4) * 0.3 for i in range(k * n)]
    bias_vals = [0.2, -0.35] if with_bias else None

    a = synop.Tensor.from_list(a_vals, [m, k])
    b = synop.Tensor.from_list(b_vals, [n, k] if transpose_b else [k, n])
    bias = synop.Tensor.from_list(bias_vals, [n]) if bias_vals is not None else None

    y = compute.matmul_epilogue(
        a, b, transpose_b=transpose_b, bias=bias, epilogue=epilogue, device="cpu"
    )
    assert y.shape == [m, n]
    got = y.tolist()
    ref = _ref_matmul_epilogue(a_vals, b_vals, m, k, n, transpose_b, bias_vals, epilogue)
    for g, r in zip(got, ref):
        assert abs(g - r) < 1e-4, f"epilogue={epilogue} bias={with_bias} tb={transpose_b}: {g} vs {r}"


def test_functional_matmul_epilogue_tracked_and_untracked() -> None:
    a = synop.Tensor.from_list([1.0, -2.0, 3.0, 4.0], [2, 2])
    b = synop.Tensor.from_list([0.5, 1.0, -1.0, 0.5], [2, 2])
    bias = synop.Tensor.from_list([0.25, -0.5], [2])

    # Inference (untracked)
    y_inf = functional.matmul_epilogue(a, b, bias=bias, epilogue="relu")
    ref = _ref_matmul_epilogue(
        a.tolist(), b.tolist(), 2, 2, 2, False, bias.tolist(), "relu"
    )
    for g, r in zip(y_inf.tolist(), ref):
        assert abs(g - r) < 1e-5

    # Tracked autograd path
    with synop.grad_engine() as eng:
        tape = eng.ensure_tape()
        ta = tape.leaf(a, requires_grad=True)
        tb = tape.leaf(b, requires_grad=True)
        y_tr = functional.matmul_epilogue(ta, tb, epilogue="relu")
        target = synop.Tensor.zeros([2, 2])
        _, loss_id = tape.mse_loss(y_tr, target)
        grads = tape.backward_from_loss(loss_id)
        ga = grads.get(ta)
        gb = grads.get(tb)
        assert ga is not None and gb is not None
        assert ga.shape == [2, 2] and gb.shape == [2, 2]
        assert any(abs(v) > 1e-6 for v in ga.tolist())
        assert any(abs(v) > 1e-6 for v in gb.tolist())


def test_graph_executor_jit_cpu_and_optional_cuda_graph() -> None:
    n = 64
    tr = GraphTracer()
    x = tr.input([8, 8], DType.from_name("f32"))
    b = tr.input([8, 8], DType.from_name("f32"))
    y = tr.silu(tr.add(x, b))
    graph = tr.finish([y])

    x_vals = [float((i % 13) - 6) * 0.2 for i in range(n)]
    b_vals = [float((i % 7) - 3) * 0.15 for i in range(n)]
    ref = [_silu(xv + bv) for xv, bv in zip(x_vals, b_vals)]

    exec_cpu = GraphExecutor.compile(graph, optimize=True, jit=True, device="cpu")
    exec_cpu.set_input_f32(0, x_vals)
    exec_cpu.set_input_f32(1, b_vals)
    exec_cpu.execute()
    out_cpu = exec_cpu.read_output_f32(0)
    for g, r in zip(out_cpu, ref):
        assert abs(g - r) < 1e-5

    if _cuda_available():
        # CUDA NVRTC Auto-Fusion JIT + CUDA Graph capture & replay
        exec_gpu = GraphExecutor.compile(graph, optimize=True, jit=True, device="cuda")
        exec_gpu.set_input_f32(0, x_vals)
        exec_gpu.set_input_f32(1, b_vals)
        exec_gpu.capture_cuda_graph()
        exec_gpu.replay_cuda_graph()
        out_gpu = exec_gpu.read_output_f32(0)
        for g, r in zip(out_gpu, ref):
            assert abs(g - r) < 1e-5

        # cuBLASLt native hardware epilogue parity on CUDA
        a_t = synop.Tensor.from_list([0.25 * ((i % 7) - 3) for i in range(16 * 16)], [16, 16])
        b_t = synop.Tensor.from_list([0.2 * ((i % 5) - 2) for i in range(16 * 16)], [16, 16])
        bias_t = synop.Tensor.from_list([0.1 * ((i % 3) - 1) for i in range(16)], [16])
        for epi in ("none", "relu", "gelu"):
            y_cpu = compute.matmul_epilogue(a_t, b_t, bias=bias_t, epilogue=epi, device="cpu")
            y_gpu = compute.matmul_epilogue(a_t, b_t, bias=bias_t, epilogue=epi, device="cuda")
            for vc, vg in zip(y_cpu.tolist(), y_gpu.tolist()):
                assert abs(vc - vg) < 1e-4, f"CUDA cuBLASLt epilogue={epi} mismatch: {vc} vs {vg}"
