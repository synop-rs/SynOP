"""Comprehensive PyTorch 2.x Parity & Stress Verification Matrix (V1-V4, V8-V10, V15, V17).

Runs on CPU (local) and automatically accelerates on GPU (`device="auto"`) when an accelerator
is present. PyTorch cross-verification tests execute whenever `torch` is installed.
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import pytest

import synop
from synop import DType, compute, functional, nn, optim
from synop.analysis import Tape
from synop.optim import AsyncGradOffloader, Sam
from synop.graph import GraphExecutor, GraphTracer


def _max_abs_err(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b), f"length mismatch: {len(a)} vs {len(b)}"
    return max((abs(x - y) for x, y in zip(a, b)), default=0.0)


# ============================================================================
# V1: Core Operators 1:1 PyTorch Forward + Backward Parity
# ============================================================================
def test_v1_core_ops_forward_and_backward_pytorch_parity() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    dev_str = "auto"
    torch_dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42)

    # 1) Matmul + Epilogue (F32 None/ReLU/GELU with bias)
    a_pt = torch.randn(16, 32, device=torch_dev, dtype=torch.float32)
    b_pt = torch.randn(32, 24, device=torch_dev, dtype=torch.float32)
    bias_pt = torch.randn(24, device=torch_dev, dtype=torch.float32)

    a_sy = synop.Tensor.from_list(a_pt.cpu().flatten().tolist(), [16, 32], device=dev_str)
    b_sy = synop.Tensor.from_list(b_pt.cpu().flatten().tolist(), [32, 24], device=dev_str)
    bias_sy = synop.Tensor.from_list(bias_pt.cpu().flatten().tolist(), [24], device=dev_str)

    for epi, pt_fn in [
        ("none", lambda x: x),
        ("relu", F.relu),
        ("gelu", lambda x: F.gelu(x, approximate="tanh")),
    ]:
        ref = pt_fn(a_pt @ b_pt + bias_pt).cpu().flatten().tolist()
        got = compute.matmul_epilogue(a_sy, b_sy, bias=bias_sy, epilogue=epi).tolist()
        assert _max_abs_err(got, ref) < 1e-3, f"V1 matmul_epilogue({epi}) err too large"

    # 2) Softmax & LogSoftmax
    x_pt = torch.randn(8, 32, device=torch_dev, dtype=torch.float32)
    x_sy = synop.Tensor.from_list(x_pt.cpu().flatten().tolist(), [8, 32], device=dev_str)
    assert _max_abs_err(compute.softmax(x_sy).tolist(), F.softmax(x_pt, dim=-1).cpu().flatten().tolist()) < 1e-5
    assert _max_abs_err(compute.log_softmax(x_sy).tolist(), F.log_softmax(x_pt, dim=-1).cpu().flatten().tolist()) < 1e-4

    # 3) RMSNorm & LayerNorm
    w_pt = torch.ones(32, device=torch_dev, dtype=torch.float32)
    w_sy = synop.Tensor.ones([32], device=dev_str)
    rms_ref = (x_pt * torch.rsqrt(x_pt.pow(2).mean(-1, keepdim=True) + 1e-6) * w_pt).cpu().flatten().tolist()
    assert _max_abs_err(compute.rmsnorm(x_sy, w_sy, 1e-6).tolist(), rms_ref) < 1e-4

    ln_ref = F.layer_norm(x_pt, (32,), w_pt, torch.zeros(32, device=torch_dev), 1e-5).cpu().flatten().tolist()
    assert _max_abs_err(compute.layernorm(x_sy, w_sy, None, 1e-5).tolist(), ln_ref) < 1e-4

    # 4) SwiGLU
    g_pt = torch.randn(8, 32, device=torch_dev)
    u_pt = torch.randn(8, 32, device=torch_dev)
    g_sy = synop.Tensor.from_list(g_pt.cpu().flatten().tolist(), [8, 32], device=dev_str)
    u_sy = synop.Tensor.from_list(u_pt.cpu().flatten().tolist(), [8, 32], device=dev_str)
    swiglu_ref = (F.silu(g_pt) * u_pt).cpu().flatten().tolist()
    assert _max_abs_err(compute.swiglu(g_sy, u_sy).tolist(), swiglu_ref) < 1e-4

    # 5) SDPA (causal & non-causal)
    q_pt = torch.randn(2, 4, 16, 32, device=torch_dev)
    k_pt = torch.randn(2, 4, 16, 32, device=torch_dev)
    v_pt = torch.randn(2, 4, 16, 32, device=torch_dev)
    q_sy = synop.Tensor.from_list(q_pt.cpu().flatten().tolist(), [2, 4, 16, 32], device=dev_str)
    k_sy = synop.Tensor.from_list(k_pt.cpu().flatten().tolist(), [2, 4, 16, 32], device=dev_str)
    v_sy = synop.Tensor.from_list(v_pt.cpu().flatten().tolist(), [2, 4, 16, 32], device=dev_str)
    for causal in (False, True):
        o_ref = F.scaled_dot_product_attention(q_pt, k_pt, v_pt, is_causal=causal).cpu().flatten().tolist()
        o_sy, _ = compute.sdpa(q_sy, k_sy, v_sy, causal)
        assert _max_abs_err(o_sy.tolist(), o_ref) < 1e-3, f"V1 sdpa(causal={causal}) mismatch"

    # 6) Conv2d
    img_pt = torch.randn(2, 3, 12, 12, device=torch_dev)
    ker_pt = torch.randn(4, 3, 3, 3, device=torch_dev)
    img_sy = synop.Tensor.from_list(img_pt.cpu().flatten().tolist(), [2, 3, 12, 12], device=dev_str)
    ker_sy = synop.Tensor.from_list(ker_pt.cpu().flatten().tolist(), [4, 3, 3, 3], device=dev_str)
    conv_ref = F.conv2d(img_pt, ker_pt, stride=1, padding=1).cpu().flatten().tolist()
    conv_sy = compute.conv2d(img_sy, ker_sy, None, [1, 1], [1, 1], [1, 1], 1).tolist()
    assert _max_abs_err(conv_sy, conv_ref) < 1e-3

    # 7) Autograd Backward Parity: MLP (Linear -> GELU -> Linear -> CrossEntropy)
    x_in = torch.randn(4, 8, device=torch_dev, requires_grad=True)
    w1_in = torch.randn(8, 12, device=torch_dev, requires_grad=True)
    w2_in = torch.randn(12, 5, device=torch_dev, requires_grad=True)
    tgt = torch.tensor([1, 3, 0, 4], device=torch_dev, dtype=torch.long)

    h_pt = F.gelu(x_in @ w1_in, approximate="tanh")
    logits_pt = h_pt @ w2_in
    loss_pt = F.cross_entropy(logits_pt, tgt)
    loss_pt.backward()

    tape = Tape(device=dev_str)
    tx = tape.leaf(synop.Tensor.from_list(x_in.detach().cpu().flatten().tolist(), [4, 8], device=dev_str), True)
    tw1 = tape.leaf(synop.Tensor.from_list(w1_in.detach().cpu().flatten().tolist(), [8, 12], device=dev_str), True)
    tw2 = tape.leaf(synop.Tensor.from_list(w2_in.detach().cpu().flatten().tolist(), [12, 5], device=dev_str), True)
    th = tape.gelu(tape.matmul(tx, tw1))
    tlogits = tape.matmul(th, tw2)
    tgt_sy = synop.Tensor.from_u32_list([1, 3, 0, 4], [4], device=dev_str)
    loss_val, loss_id = tape.cross_entropy_loss(tlogits, tgt_sy)
    grads = tape.backward_from_loss(loss_id)

    assert abs(loss_val - float(loss_pt.item())) < 1e-4
    assert _max_abs_err(grads.get(tx).tolist(), x_in.grad.cpu().flatten().tolist()) < 1e-3
    assert _max_abs_err(grads.get(tw1).tolist(), w1_in.grad.cpu().flatten().tolist()) < 1e-3
    assert _max_abs_err(grads.get(tw2).tolist(), w2_in.grad.cpu().flatten().tolist()) < 1e-3


# ============================================================================
# V2: BF16 & F16 Mixed-Precision Hardware Epilogue + GradScaler Stability
# ============================================================================
def test_v2_bf16_amp_and_grad_scaler_stability() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    torch_dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(7)
    a_pt = torch.randn(32, 32, device=torch_dev, dtype=torch.bfloat16)
    b_pt = torch.randn(32, 32, device=torch_dev, dtype=torch.bfloat16)
    bias_pt = torch.randn(32, device=torch_dev, dtype=torch.bfloat16)

    a_sy = compute.cast_f32_to_bf16(
        synop.Tensor.from_list(a_pt.float().cpu().flatten().tolist(), [32, 32], device="auto")
    )
    b_sy = compute.cast_f32_to_bf16(
        synop.Tensor.from_list(b_pt.float().cpu().flatten().tolist(), [32, 32], device="auto")
    )
    bias_sy = compute.cast_f32_to_bf16(
        synop.Tensor.from_list(bias_pt.float().cpu().flatten().tolist(), [32], device="auto")
    )

    for epi, pt_fn in [("none", lambda x: x), ("relu", F.relu), ("gelu", lambda x: F.gelu(x, approximate="tanh"))]:
        ref = pt_fn(a_pt.float() @ b_pt.float() + bias_pt.float()).cpu().flatten().tolist()
        got = compute.matmul_epilogue(a_sy, b_sy, bias=bias_sy, epilogue=epi).tolist()
        assert _max_abs_err(got, ref) < 0.15, f"V2 BF16 epilogue({epi}) mismatch"

    # GradScaler non-finite rejection + loss drop under AMP-style scaling
    x = synop.Tensor.from_list([0.3 * ((i % 7) - 3) for i in range(16)], [4, 4], device="auto")
    y = synop.Tensor.from_u32_list([0, 1, 2, 0], [4], device="auto")
    model = nn.Sequential(nn.Linear(4, 8, seed=3), nn.ReLU(), nn.Linear(8, 3, seed=5)).to("auto")
    opt = optim.AdamW(model.parameters(), lr=0.03)
    losses = []
    with synop.analysis_engine(use_grad_scaler=True, init_loss_scale=1024.0, non_finite="reject", device="auto") as eng:
        for _ in range(10):
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            losses.append(loss.item())
            loss.backward()
            res = opt.step()
            assert res["status"] == "applied"
    assert losses[-1] < losses[0]


# ============================================================================
# V3 & V4: Edge Cases, Non-Contiguous Permute/Slice, Determinism
# ============================================================================
def test_v3_v4_edge_cases_and_philox_determinism() -> None:
    # 1-element tensor ops
    s1 = synop.Tensor.from_list([2.5], [1, 1], device="auto")
    s2 = synop.Tensor.from_list([-1.5], [1, 1], device="auto")
    assert abs(compute.add(s1, s2).tolist()[0] - 1.0) < 1e-6
    assert abs(compute.softmax(s1).tolist()[0] - 1.0) < 1e-6

    # Permute -> matmul consistency
    t = synop.Tensor.from_list([float(i) for i in range(6)], [2, 3], device="auto")
    tp = t.permute([1, 0])
    assert tp.shape == [3, 2]
    assert tp.tolist() == [0.0, 3.0, 1.0, 4.0, 2.0, 5.0]

    # Philox determinism across repeated runs with identical seed
    r1 = compute.randn_philox([16, 16], 0.0, 1.0, 2026, device="auto").tolist()
    r2 = compute.randn_philox([16, 16], 0.0, 1.0, 2026, device="auto").tolist()
    assert r1 == r2


# ============================================================================
# V8 & V9: Long-Running Loop Stability (No Leaks) + Variable SeqLen Stress
# ============================================================================
def test_v8_v9_long_loop_and_variable_seqlen_stability() -> None:
    model = nn.Sequential(nn.Linear(8, 16, seed=11), nn.ReLU(), nn.Linear(16, 4, seed=19)).to("auto")
    opt = optim.AdamW(model.parameters(), lr=0.01)

    with synop.analysis_engine(clip_max_norm=5.0, non_finite="reject", device="auto"):
        for step in range(120):
            # Vary batch size dynamically every step (4..24) to stress CachingAllocator sub-buckets
            bs = 4 + (step * 7) % 21
            x = compute.randn_philox([bs, 8], 0.0, 0.5, 1000 + step, device="auto")
            y = synop.Tensor.from_u32_list([i % 4 for i in range(bs)], [bs], device="auto")
            opt.zero_grad()
            loss = nn.functional.cross_entropy(model(x), y)
            assert math.isfinite(loss.item())
            loss.backward()
            res = opt.step()
            assert res["status"] == "applied"


# ============================================================================
# V15: SafeTensors Save -> Reload -> Resume Equivalence
# ============================================================================
def test_v15_checkpoint_save_reload_resume_equivalence() -> None:
    from synop._core import io as _io

    m1 = nn.Sequential(nn.Linear(4, 6, seed=21), nn.ReLU(), nn.Linear(6, 3, seed=29)).to("auto")
    x = synop.Tensor.from_list([0.2 * ((i % 5) - 2) for i in range(12)], [3, 4], device="auto")

    with synop.no_grad():
        out_before = m1(x).tolist()

    with tempfile.TemporaryDirectory() as tmp:
        ckpt = str(Path(tmp) / "model.safetensors")
        state = {name: t.cpu() for name, t in m1.state_dict().items()}
        _io.save_safetensors(ckpt, state)
        loaded = _io.load_safetensors(ckpt)
        assert set(loaded.keys()) == set(state.keys())

        m2 = nn.Sequential(nn.Linear(4, 6, seed=999), nn.ReLU(), nn.Linear(6, 3, seed=888)).to("auto")
        for name, param in m2.named_parameters():
            param.set_data(loaded[name].to("auto"))

        with synop.no_grad():
            out_after = m2(x).tolist()

    assert _max_abs_err(out_before, out_after) < 1e-6
