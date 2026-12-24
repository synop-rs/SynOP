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
    with synop.analysis_engine() as eng:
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


def test_graph_executor_jit_device_agnostic_auto_and_capture() -> None:
    n = 64
    tr = GraphTracer()
    x = tr.input([8, 8], DType.from_name("f32"))
    b = tr.input([8, 8], DType.from_name("f32"))
    y = tr.silu(tr.add(x, b))
    graph = tr.finish([y])

    x_vals = [float((i % 13) - 6) * 0.2 for i in range(n)]
    b_vals = [float((i % 7) - 3) * 0.15 for i in range(n)]
    ref = [_silu(xv + bv) for xv, bv in zip(x_vals, b_vals)]

    # Explicit synop.Device object (CPU)
    exec_cpu = GraphExecutor.compile(graph, optimize=True, jit=True, device=synop.Device.cpu())
    assert exec_cpu.device_kind == "DeviceKind(1)" or "CPU" in exec_cpu.device_kind.upper()
    exec_cpu.set_input_f32(0, x_vals)
    exec_cpu.set_input_f32(1, b_vals)
    exec_cpu.execute()
    out_cpu = exec_cpu.read_output_f32(0)
    for g, r in zip(out_cpu, ref):
        assert abs(g - r) < 1e-5

    # Device-agnostic "auto" selection: picks highest-priority accelerator if present, else CPU
    exec_auto = GraphExecutor.compile(graph, optimize=True, jit=True, device="auto")
    exec_auto.set_input_f32(0, x_vals)
    exec_auto.set_input_f32(1, b_vals)
    if exec_auto.supports_graph_capture:
        exec_auto.capture_graph()
        exec_auto.replay_graph()
    else:
        exec_auto.execute()
    out_auto = exec_auto.read_output_f32(0)
    for g, r in zip(out_auto, ref):
        assert abs(g - r) < 1e-5

    # Device-agnostic matmul_epilogue parity ("cpu" vs "auto")
    a_t = synop.Tensor.from_list([0.25 * ((i % 7) - 3) for i in range(16 * 16)], [16, 16])
    b_t = synop.Tensor.from_list([0.2 * ((i % 5) - 2) for i in range(16 * 16)], [16, 16])
    bias_t = synop.Tensor.from_list([0.1 * ((i % 3) - 1) for i in range(16)], [16])
    for epi in ("none", "relu", "gelu"):
        y_cpu = compute.matmul_epilogue(
            a_t, b_t, bias=bias_t, epilogue=epi, device=synop.Device.cpu()
        )
        y_auto = compute.matmul_epilogue(a_t, b_t, bias=bias_t, epilogue=epi, device="auto")
        for vc, va in zip(y_cpu.tolist(), y_auto.tolist()):
            assert abs(vc - va) < 1e-4, f"auto epilogue={epi} mismatch: {vc} vs {va}"


def test_device_resident_eager_chaining_and_bf16_epilogue() -> None:
    """Device-resident `Tensor.to("auto")` chains Eager ops with zero intermediate host copies
    and verifies BF16 hardware `matmul_epilogue` parity against F32 reference."""
    m, k, n = 16, 16, 16
    a_cpu = synop.Tensor.from_list([0.2 * ((i % 7) - 3) for i in range(m * k)], [m, k])
    b_cpu = synop.Tensor.from_list([0.15 * ((i % 5) - 2) for i in range(k * n)], [k, n])
    bias_cpu = synop.Tensor.from_list([0.1 * ((i % 3) - 1) for i in range(n)], [n])
    gamma_cpu = synop.Tensor.ones([n])

    # CPU reference chain: matmul_epilogue(gelu) -> rmsnorm -> softmax
    y_ref = compute.matmul_epilogue(a_cpu, b_cpu, bias=bias_cpu, epilogue="gelu")
    z_ref = compute.rmsnorm(y_ref, gamma_cpu, 1e-6)
    p_ref = compute.softmax(z_ref)

    # Device-resident Eager chain on "auto" (accelerator when available, else CPU)
    a_dev = a_cpu.to("auto")
    b_dev = b_cpu.to("auto")
    bias_dev = bias_cpu.to("auto")
    gamma_dev = gamma_cpu.to("auto")
    target_dev = a_dev.device

    y_dev = compute.matmul_epilogue(a_dev, b_dev, bias=bias_dev, epilogue="gelu")
    assert y_dev.device == target_dev
    z_dev = compute.rmsnorm(y_dev, gamma_dev, 1e-6)
    assert z_dev.device == target_dev
    p_dev = compute.softmax(z_dev)
    assert p_dev.device == target_dev

    for vr, vd in zip(p_ref.tolist(), p_dev.tolist()):
        assert abs(vr - vd) < 1e-4, f"device-resident chain mismatch: {vr} vs {vd}"

    # Round-trip back to CPU
    assert p_dev.cpu().device == synop.Device.cpu()

    # BF16 mixed-precision hardware epilogue parity (F32 -> BF16 -> matmul_epilogue(relu/gelu) -> F32)
    a_bf16 = compute.cast_f32_to_bf16(a_dev)
    b_bf16 = compute.cast_f32_to_bf16(b_dev)
    bias_bf16 = compute.cast_f32_to_bf16(bias_dev)
    assert a_bf16.device == target_dev
    for epi in ("relu", "gelu"):
        y_bf16 = compute.matmul_epilogue(a_bf16, b_bf16, bias=bias_bf16, epilogue=epi)
        assert y_bf16.device == target_dev
        assert y_bf16.dtype == DType.from_name("bf16")
        y_f32_ref = compute.matmul_epilogue(a_cpu, b_cpu, bias=bias_cpu, epilogue=epi)
        max_err = max(abs(r - g) for r, g in zip(y_f32_ref.tolist(), y_bf16.tolist()))
        assert max_err < 3e-2, f"BF16 epilogue={epi} max_err={max_err} too large"


def test_device_resident_nn_sequential_training_loop() -> None:
    """Full PyTorch-style `model.to("auto")` + `grad_engine(device="auto")` + `AdamW` training loop
    executes entirely on the selected hardware backend (GPU on accelerator hosts, CPU otherwise)."""
    from synop import nn, optim

    x = synop.Tensor.from_list(
        [0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9, 0.1, 0.4, -0.5, 0.6],
        [3, 4],
    ).to("auto")
    y = synop.Tensor.from_u32_list([0, 2, 1], [3]).to("auto")
    target_dev = x.device

    model = nn.Sequential(
        nn.Linear(4, 8, seed=7),
        nn.ReLU(),
        nn.Linear(8, 3, seed=13),
    ).to("auto")
    for p in model.parameters():
        assert p.device == target_dev

    optimizer = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    losses: list[float] = []
    with synop.analysis_engine(clip_max_norm=5.0, non_finite="reject", device="auto") as eng:
        for _ in range(8):
            optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            losses.append(loss.item())
            loss.backward()
            res = optimizer.step()
            assert res["status"] == "applied"
            assert res["grad_norm"] > 0.0
        assert eng.step_count == 8
        assert eng.skipped_non_finite == 0

    assert losses[-1] < losses[0], f"expected loss drop on {target_dev}: {losses[0]} -> {losses[-1]}"
    for p in model.parameters():
        assert p.device == target_dev

    # Inference on same device with zero host round-trip
    with synop.no_grad():
        pred = model(x)
        assert pred.device == target_dev
        assert pred.shape == [3, 3]


def test_device_resident_sdpa_conv2d_and_losses() -> None:
    """Verifies newly device-aware `sdpa`, `rope`, `conv2d`, `sum_dim`, and loss kernels
    execute directly on `"auto"` resident tensors and match CPU reference."""
    # SDPA + RoPE on [1, 2, 4, 8]
    q_cpu = synop.Tensor.from_list([0.1 * ((i % 9) - 4) for i in range(64)], [1, 2, 4, 8])
    k_cpu = synop.Tensor.from_list([0.1 * ((i % 7) - 3) for i in range(64)], [1, 2, 4, 8])
    v_cpu = synop.Tensor.from_list([0.1 * ((i % 5) - 2) for i in range(64)], [1, 2, 4, 8])
    q_dev, k_dev, v_dev = q_cpu.to("auto"), k_cpu.to("auto"), v_cpu.to("auto")
    target_dev = q_dev.device

    q_rope_ref = compute.rope(q_cpu, 10000.0, 0)
    q_rope_dev = compute.rope(q_dev, 10000.0, 0)
    assert q_rope_dev.device == target_dev
    o_ref, _ = compute.sdpa(q_rope_ref, k_cpu, v_cpu, True)
    o_dev, lse_dev = compute.sdpa(q_rope_dev, k_dev, v_dev, True)
    assert o_dev.device == target_dev and lse_dev.device == target_dev
    for r, d in zip(o_ref.tolist(), o_dev.tolist()):
        assert abs(r - d) < 1e-4

    # Conv2d on [1, 2, 5, 5] with [3, 2, 3, 3] kernel
    img_cpu = synop.Tensor.from_list([0.1 * ((i % 11) - 5) for i in range(50)], [1, 2, 5, 5])
    ker_cpu = synop.Tensor.from_list([0.1 * ((i % 7) - 3) for i in range(54)], [3, 2, 3, 3])
    conv_ref = compute.conv2d(img_cpu, ker_cpu)
    conv_dev = compute.conv2d(img_cpu.to("auto"), ker_cpu.to("auto"))
    assert conv_dev.device == target_dev
    for r, d in zip(conv_ref.tolist(), conv_dev.tolist()):
        assert abs(r - d) < 1e-4

    # sum_dim + mse_loss_fwd_bwd on device-resident tensors
    s_ref = compute.sum_dim(conv_ref, -1, False)
    s_dev = compute.sum_dim(conv_dev, -1, False)
    assert s_dev.device == target_dev
    for r, d in zip(s_ref.tolist(), s_dev.tolist()):
        assert abs(r - d) < 1e-4

    tgt_cpu = synop.Tensor.zeros(list(s_ref.shape))
    loss_ref, grad_ref = compute.mse_loss_fwd_bwd(s_ref, tgt_cpu)
    loss_dev, grad_dev = compute.mse_loss_fwd_bwd(s_dev, tgt_cpu.to("auto"))
    assert grad_dev.device == target_dev
    assert abs(loss_ref - loss_dev) < 1e-4
    for r, d in zip(grad_ref.tolist(), grad_dev.tolist()):
        assert abs(r - d) < 1e-4


def test_direct_device_tensor_and_rng_allocation() -> None:
    """Tensor factories (`zeros`, `ones`, `from_list`) and RNG generators (`Generator`,
    `randn_philox`, `rand_uniform_philox`) allocate directly on `device="auto"` without CPU hop."""
    z = synop.Tensor.zeros([4, 4], device="auto")
    o = synop.Tensor.ones([4, 4], device="auto")
    f = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2], device="auto")
    g = compute.Generator(42)
    r1 = g.rand([4, 4], device="auto")
    r2 = g.randn([4, 4], device="auto")
    r3 = compute.randn_philox([4, 4], 0.0, 1.0, 7, device="auto")

    target_dev = z.device
    assert o.device == target_dev
    assert f.device == target_dev
    assert r1.device == target_dev
    assert r2.device == target_dev
    assert r3.device == target_dev
    assert sum(z.tolist()) == 0.0
    assert sum(o.tolist()) == 16.0
    assert f.tolist() == [1.0, 2.0, 3.0, 4.0]
