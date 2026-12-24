"""End-to-end tests for Rust-backed GradEngine + PyTorch-style Module/Sequential/optim API."""

from __future__ import annotations

import pytest

import synop
from synop import nn, optim


def _sample_batch() -> tuple[synop.Tensor, synop.Tensor]:
    x = synop.Tensor.from_list(
        [0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9, 0.1, 0.4, -0.5, 0.6],
        [3, 4],
    )
    y = synop.Tensor.from_u32_list([0, 2, 1], [3])
    return x, y


def test_pytorch_style_sequential_training_reduces_loss() -> None:
    x, y = _sample_batch()
    model = nn.Sequential(
        nn.Linear(4, 8, seed=7),
        nn.ReLU(),
        nn.Linear(8, 3, seed=13),
    )
    optimizer = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)

    losses: list[float] = []
    with synop.analysis_engine(clip_max_norm=5.0, non_finite="reject") as eng:
        for _ in range(6):
            optimizer.zero_grad()
            logits = model(x)
            loss = nn.functional.cross_entropy(logits, y)
            losses.append(loss.item())
            loss.backward()
            res = optimizer.step()
            assert res["status"] == "applied"
            assert res["grad_norm"] > 0.0
        assert eng.step_count == 6
        assert eng.skipped_non_finite == 0

    assert losses[-1] < losses[0], f"expected loss drop: {losses[0]} -> {losses[-1]}"


def test_grad_engine_accumulation_hook_and_freeze() -> None:
    x, y = _sample_batch()
    fc1 = nn.Linear(4, 8, seed=7)
    fc2 = nn.Linear(8, 3, seed=13)
    model = nn.Sequential(fc1, nn.ReLU(), fc2)

    fc1_w_before = fc1.weight.tolist()
    fc1.weight_param.freeze()

    optimizer = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)
    hook_calls: list[int] = []

    with synop.analysis_engine(clip_max_norm=5.0, accum_steps=2, non_finite="reject") as eng:
        eng.register_grad_hook(fc2.weight_param, lambda pid, g: hook_calls.append(pid) or g)

        # Micro-step 1: accumulating
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        bwd1 = loss.backward()
        assert bwd1["status"] == "accumulating"
        step1 = optimizer.step()
        assert step1["status"] == "accumulating"
        assert len(hook_calls) == 0

        # Micro-step 2: hook fires & optimizer applies
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        bwd2 = loss.backward()
        assert bwd2["status"] == "ready"
        step2 = optimizer.step()
        assert step2["status"] == "applied"
        assert len(hook_calls) == 1

    assert fc1.weight.tolist() == fc1_w_before, "frozen parameter must remain unchanged"


def test_grad_engine_rejects_nan_injected_by_hook() -> None:
    x, y = _sample_batch()
    fc1 = nn.Linear(4, 8, seed=7)
    fc2 = nn.Linear(8, 3, seed=13)
    model = nn.Sequential(fc1, nn.ReLU(), fc2)
    orig_w2 = fc2.weight.tolist()

    optimizer = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)

    def inject_nan(_pid: int, grad: synop.Tensor) -> synop.Tensor:
        vals = grad.tolist()
        vals[0] = float("nan")
        return synop.Tensor.from_list(vals, list(grad.shape))

    with synop.analysis_engine(non_finite="reject") as eng:
        eng.register_grad_hook(fc2.weight_param, inject_nan)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        outcome = optimizer.step()
        assert outcome["status"] == "skipped_non_finite"
        assert eng.skipped_non_finite == 1

    assert fc2.weight.tolist() == orig_w2, "weights must not be mutated on NaN gradient"


def test_grad_engine_strict_error_raises_on_nan() -> None:
    x, y = _sample_batch()
    fc1 = nn.Linear(4, 3, seed=7)
    model = nn.Sequential(fc1)
    optimizer = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)

    def inject_inf(_pid: int, grad: synop.Tensor) -> synop.Tensor:
        vals = grad.tolist()
        vals[0] = float("inf")
        return synop.Tensor.from_list(vals, list(grad.shape))

    with synop.analysis_engine(non_finite="strict") as eng:
        eng.register_grad_hook(fc1.weight_param, inject_inf)
        logits = model(x)
        loss = nn.functional.cross_entropy(logits, y)
        loss.backward()
        with pytest.raises(RuntimeError):
            optimizer.step()


def test_no_grad_returns_plain_tensor_inference() -> None:
    x, _ = _sample_batch()
    model = nn.Sequential(nn.Linear(4, 8, seed=7), nn.ReLU(), nn.Linear(8, 3, seed=13))
    with synop.no_grad():
        out = model(x)
        assert isinstance(out, synop.Tensor)
        assert list(out.shape) == [3, 3]
