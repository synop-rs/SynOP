"""Tests for root Tensor ops (cat/stack/where/masked_fill/clamp/argmax/topk/gather/cumsum/tril/triu),
Activation Checkpointing (`checkpoint_sequential`), and BF16 `sdpa_bwd` on CPU & CUDA.
"""

from __future__ import annotations

import pytest
import synop


@pytest.mark.parametrize("dev", ["cpu", "auto"])
def test_tensor_core_utility_ops(dev: str):
    a = synop.Tensor.from_list([1.0, 2.0, 3.0, 4.0], [2, 2]).to(dev)
    b = synop.Tensor.from_list([5.0, 6.0, 7.0, 8.0], [2, 2]).to(dev)

    # cat & stack
    c0 = synop.cat([a, b], dim=0)
    assert c0.shape == [4, 2]
    assert c0.to("cpu").tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

    c1 = synop.cat([a, b], dim=-1)
    assert c1.shape == [2, 4]
    assert c1.to("cpu").tolist() == [1.0, 2.0, 5.0, 6.0, 3.0, 4.0, 7.0, 8.0]

    st = synop.stack([a, b], dim=0)
    assert st.shape == [2, 2, 2]
    assert st.to("cpu").tolist() == [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]

    # where & masked_fill & clamp
    mask = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0], [2, 2]).to(dev)
    w = synop.where(mask, a, b)
    assert w.to("cpu").tolist() == [1.0, 6.0, 7.0, 4.0]

    mf = a.masked_fill(mask, -9.0)
    assert mf.to("cpu").tolist() == [-9.0, 2.0, 3.0, -9.0]

    cl = b.clamp(min=6.0, max=7.0)
    assert cl.to("cpu").tolist() == [6.0, 6.0, 7.0, 7.0]

    # tril & triu & cumsum
    assert a.tril().to("cpu").tolist() == [1.0, 0.0, 3.0, 4.0]
    assert a.triu().to("cpu").tolist() == [1.0, 2.0, 0.0, 4.0]
    assert a.cumsum(dim=-1).to("cpu").tolist() == [1.0, 3.0, 3.0, 7.0]

    # argmax & topk & gather
    scores = synop.Tensor.from_list([0.2, 0.9, 0.5, 0.7, 0.1, 0.8], [2, 3]).to(dev)
    am = scores.argmax(dim=-1)
    assert am.to("cpu").tolist() == [1, 2]

    vals, idxs = synop.topk(scores, k=2, dim=-1, largest=True)
    assert vals.shape == [2, 2]
    v_list = vals.to("cpu").tolist()
    assert abs(v_list[0] - 0.9) < 1e-5 and abs(v_list[1] - 0.5) < 1e-5
    assert idxs.to("cpu").tolist() == [1, 2, 2, 0]

    gathered = synop.gather(scores, dim=-1, index=idxs)
    g_list = gathered.to("cpu").tolist()
    assert all(abs(x - y) < 1e-5 for x, y in zip(g_list, v_list))


def test_activation_checkpointing_matches_standard_backward():
    dev = "auto"

    def make_layers():
        return [
            synop.nn.Linear(16, 24, seed=11).to(dev),
            synop.nn.ReLU(),
            synop.nn.Linear(24, 24, seed=22).to(dev),
            synop.nn.ReLU(),
            synop.nn.Linear(24, 8, seed=33).to(dev),
        ]

    layers_ref = make_layers()
    layers_ckpt = make_layers()

    x = synop.Tensor.from_list([((i * 7 + 3) % 19 - 9) * 0.1 for i in range(4 * 16)], [4, 16]).to(dev)
    y = synop.Tensor.from_list([((i * 5 + 1) % 13 - 6) * 0.1 for i in range(4 * 8)], [4, 8]).to(dev)

    # Standard forward+backward
    with synop.analysis_engine(device=dev):
        h = x
        for m in layers_ref:
            h = m(h)
        loss_ref = synop.functional.mse_loss(h, y)
        loss_ref.backward()

    # Checkpointed forward+backward (3 segments)
    loss_ckpt = synop.analysis.checkpoint_sequential(
        layers_ckpt, segments=3, x=x, target=y, loss_fn=synop.functional.mse_loss, device=dev
    )
    assert abs(float(loss_ref.item()) - loss_ckpt) < 1e-5

    for mr, mc in zip(layers_ref, layers_ckpt):
        for pr, pc in zip(mr.parameters(), mc.parameters()):
            gr = pr.grad.to("cpu").tolist()
            gc = pc.grad.to("cpu").tolist()
            max_diff = max(abs(a - b) for a, b in zip(gr, gc))
            assert max_diff < 1e-4, f"checkpoint grad mismatch: {max_diff}"


def test_sdpa_bwd_bf16_gpu_native():
    q = synop.Tensor.from_list([((i * 3 + 1) % 11 - 5) * 0.05 for i in range(1 * 2 * 32 * 32)], [1, 2, 32, 32]).to("auto").cast("bf16")
    k = synop.Tensor.from_list([((i * 5 + 2) % 11 - 5) * 0.05 for i in range(1 * 2 * 32 * 32)], [1, 2, 32, 32]).to("auto").cast("bf16")
    v = synop.Tensor.from_list([((i * 7 + 3) % 11 - 5) * 0.05 for i in range(1 * 2 * 32 * 32)], [1, 2, 32, 32]).to("auto").cast("bf16")
    o, lse = synop.compute.sdpa(q, k, v, is_causal=True)
    do = synop.Tensor.from_list([0.1] * (1 * 2 * 32 * 32), [1, 2, 32, 32]).to("auto").cast("bf16")
    dq, dk, dv = synop.compute.sdpa_bwd(do, q, k, v, o, lse, is_causal=True)
    assert dq.shape == [1, 2, 32, 32]
    assert dq.dtype == synop.bfloat16
    assert dk.dtype == synop.bfloat16
    assert dv.dtype == synop.bfloat16


def test_ergonomic_tape_and_analysis_optim_namespace():
    # Canonical namespaces: synop.analysis (taping/calculus) + synop.optim (optimizers/schedulers)
    assert synop.analysis.Tape is synop.Tape
    assert synop.analysis.checkpoint_sequential is synop.checkpoint_sequential
    assert hasattr(synop.optim, "Muon") and hasattr(synop.optim, "Sam") and hasattr(synop.optim, "GradScaler")

    # 3-line ergonomic training loop via `with synop.tape() as t:` + `opt.step(grads)`
    model = synop.nn.Sequential(
        synop.nn.Linear(8, 16, device="auto"),
        synop.nn.ReLU(),
        synop.nn.Linear(16, 4, device="auto"),
    )
    opt = synop.optim.AdamW(model.parameters(), lr=1e-2)
    x = synop.Tensor.from_list([((i * 7 + 3) % 13 - 6) * 0.1 for i in range(4 * 8)], [4, 8]).to("auto")
    y = synop.Tensor.from_list([((i * 5 + 1) % 7 - 3) * 0.1 for i in range(4 * 4)], [4, 4]).to("auto")

    losses = []
    for _ in range(5):
        with synop.tape() as t:
            loss = synop.functional.mse_loss(model(x), y)
        grads = t.grad(loss, model.parameters())
        assert len(grads) == len(list(model.parameters()))
        assert all(g is not None for g in grads)
        res = opt.step(grads)
        assert res["status"] == "applied"
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0], f"expected loss to decrease under synop.tape(), got {losses}"

    # Verify legacy PyTorch/duplicate aliases fail loudly with an actionable SynOP migration guide
    import importlib, pytest

    with pytest.raises(AttributeError, match="synop.analysis"):
        _ = synop.autograd
    with pytest.raises(AttributeError, match="synop.analysis_engine"):
        _ = synop.grad_engine
    with pytest.raises(AttributeError, match="synop.analysis_engine"):
        _ = synop.calculus_engine
    with pytest.raises(ImportError, match="synop.tape"):
        importlib.import_module("synop.autograd")
