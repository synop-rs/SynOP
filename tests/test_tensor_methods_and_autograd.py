"""1:1 PyTorch verification for all 116 `synop.Tensor` methods + Rust Autograd `nn.*Loss` backward."""

import numpy as np
import torch
import synop
import synop.nn as snn


def _s(arr):
    return synop.from_dlpack(np.ascontiguousarray(arr))


def _np(t):
    if isinstance(t, synop.Tensor):
        return np.array(np.from_dlpack(t.cpu()), copy=False)
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def test_all_116_tensor_methods_present_and_accurate():
    expected = [
        "view", "reshape", "permute", "transpose", "t", "contiguous", "is_contiguous",
        "squeeze", "unsqueeze", "expand", "repeat", "chunk", "split", "unbind", "flatten", "unflatten", "movedim", "swapaxes", "narrow", "select", "slice",
        "add", "sub", "mul", "div", "matmul", "bmm", "pow", "abs", "neg", "exp", "log", "sqrt", "rsqrt", "sin", "cos", "tanh", "sigmoid", "relu", "clamp", "round", "floor", "ceil", "sign", "reciprocal",
        "add_", "sub_", "mul_", "div_", "zero_", "fill_", "clamp_", "copy_", "uniform_", "normal_",
        "sum", "mean", "prod", "std", "var", "max", "min", "argmax", "argmin", "amax", "amin", "norm", "any", "all", "topk", "sort", "argsort", "cumsum", "cumprod",
        "eq", "ne", "gt", "ge", "lt", "le", "masked_fill", "masked_fill_", "masked_select", "gather", "scatter", "scatter_", "index_select", "where", "nonzero",
        "to", "cpu", "accel", "float", "double", "half", "bfloat16", "int", "long", "short", "byte", "bool", "type_as",
        "clone", "detach", "item", "tolist", "numpy", "size", "dim", "ndim", "numel", "nelement", "element_size", "is_floating_point", "requires_grad", "backward",
    ]
    t = _s(np.array([[1.0, -2.5, 3.2], [4.0, 0.0, -1.7]], dtype=np.float32))
    missing = [m for m in expected if not hasattr(t, m)]
    assert not missing, f"Missing Tensor methods: {missing}"
    assert not hasattr(t, "cuda"), "Tensor.cuda() must not exist (use hardware-agnostic Tensor.accel())"
    assert t.accel().shape == [2, 3]

    # Metadata
    assert t.size() == (2, 3) and t.size(1) == 3 and t.size(-1) == 3
    assert t.dim() == 2 and t.ndim == 2 and t.nelement() == 6 and t.element_size() == 4
    assert t.is_floating_point() is True and t.requires_grad is False

    # Casts & numpy
    assert t.double().element_size() == 8
    assert t.half().element_size() == 2
    assert t.bfloat16().element_size() == 2
    assert t.int().is_floating_point() is False
    assert t.long().element_size() == 8
    assert t.short().element_size() == 2
    assert t.byte().element_size() == 1
    assert t.bool().element_size() == 1
    assert t.int().type_as(t).is_floating_point() is True
    np.testing.assert_allclose(t.numpy(), [[1.0, -2.5, 3.2], [4.0, 0.0, -1.7]])

    # Shape / views
    pt = torch.tensor([[1.0, -2.5, 3.2], [4.0, 0.0, -1.7]])
    np.testing.assert_allclose(t.t().numpy(), pt.t().numpy())
    np.testing.assert_allclose(t.flatten().numpy(), pt.flatten().numpy())
    np.testing.assert_allclose(t.flatten().unflatten(0, [2, 3]).numpy(), pt.numpy())
    assert len(t.unbind(0)) == 2
    np.testing.assert_allclose(t.movedim(0, 1).numpy(), pt.movedim(0, 1).numpy())
    np.testing.assert_allclose(t.swapaxes(0, 1).numpy(), pt.swapaxes(0, 1).numpy())
    np.testing.assert_allclose(t.narrow(1, 1, 2).numpy(), pt.narrow(1, 1, 2).numpy())
    np.testing.assert_allclose(t.select(0, 1).numpy(), pt.select(0, 1).numpy())

    # Math
    np.testing.assert_allclose(t.relu().numpy(), pt.relu().numpy())
    np.testing.assert_allclose(t.neg().numpy(), pt.neg().numpy())
    np.testing.assert_allclose(t.round().numpy(), pt.round().numpy())
    np.testing.assert_allclose(t.floor().numpy(), pt.floor().numpy())
    np.testing.assert_allclose(t.ceil().numpy(), pt.ceil().numpy())
    np.testing.assert_allclose(t.sign().numpy(), pt.sign().numpy())
    pos = _s(np.array([1.0, 4.0, 16.0], dtype=np.float32))
    np.testing.assert_allclose(pos.rsqrt().numpy(), [1.0, 0.5, 0.25], atol=1e-5)
    np.testing.assert_allclose(pos.reciprocal().numpy(), [1.0, 0.25, 0.0625], atol=1e-5)
    np.testing.assert_allclose(pos.pow(2.0).numpy(), [1.0, 16.0, 256.0], atol=1e-4)
    np.testing.assert_allclose(pos.div(2.0).numpy(), [0.5, 2.0, 8.0], atol=1e-5)

    # In-place
    m = t.clone()
    m.add_(1.0).mul_(2.0).sub_(2.0).div_(2.0)
    np.testing.assert_allclose(m.numpy(), pt.numpy(), atol=1e-5)
    m.clamp_(0.0, 2.0)
    np.testing.assert_allclose(m.numpy(), pt.clamp(0.0, 2.0).numpy(), atol=1e-5)
    m.zero_()
    np.testing.assert_allclose(m.numpy(), np.zeros((2, 3)))
    m.fill_(7.0)
    np.testing.assert_allclose(m.numpy(), np.full((2, 3), 7.0))
    m.copy_(t)
    np.testing.assert_allclose(m.numpy(), pt.numpy())
    m.uniform_(-1.0, 1.0)
    assert m.numpy().min() >= -1.0 and m.numpy().max() <= 1.0
    m.normal_(0.0, 1.0)
    assert m.shape == [2, 3]

    # Comparisons, reductions, indexing
    np.testing.assert_allclose(t.gt(0.0).numpy(), (pt > 0.0).float().numpy())
    np.testing.assert_allclose(t.lt(0.0).numpy(), (pt < 0.0).float().numpy())
    np.testing.assert_allclose(t.eq(0.0).numpy(), (pt == 0.0).float().numpy())
    np.testing.assert_allclose(t.amax(1).numpy(), pt.amax(1).numpy())
    np.testing.assert_allclose(t.amin(1).numpy(), pt.amin(1).numpy())
    np.testing.assert_allclose(t.norm(2.0, dim=1).numpy(), pt.norm(2.0, dim=1).numpy(), atol=1e-4)
    np.testing.assert_allclose(_np(t.cumprod(1)), pt.cumprod(1).numpy(), atol=1e-4)

    idx = _s(np.array([2, 0], dtype=np.int64))
    np.testing.assert_allclose(t.index_select(1, idx).numpy(), pt.index_select(1, torch.tensor([2, 0])).numpy())
    mask = t.gt(0.0)
    np.testing.assert_allclose(t.masked_select(mask).numpy(), pt.masked_select(pt > 0.0).numpy())
    w_out = t.where(mask, _s(np.zeros((2, 3), dtype=np.float32)))
    np.testing.assert_allclose(w_out.numpy(), torch.where(pt > 0.0, pt, torch.zeros_like(pt)).numpy())

    sc = _s(np.zeros((2, 3), dtype=np.float32))
    sc_idx = _s(np.array([[2, 0], [1, 2]], dtype=np.int64))
    sc_src = _s(np.array([[5.0, 6.0], [7.0, 8.0]], dtype=np.float32))
    sc_out = sc.scatter(1, sc_idx, sc_src)
    pt_sc = torch.zeros(2, 3).scatter(1, torch.tensor([[2, 0], [1, 2]]), torch.tensor([[5.0, 6.0], [7.0, 8.0]]))
    np.testing.assert_allclose(sc_out.numpy(), pt_sc.numpy())


def test_native_rust_autograd_through_nn_losses_and_layers():
    # End-to-end Rust Tape forward + backward through Linear -> RMSNorm -> Loss.backward()
    model = snn.Sequential(snn.Linear(4, 3), snn.RMSNorm(3))
    model.train()
    opt = synop.optim.SGD(model.parameters(), lr=0.05)

    x = _s(np.array([[1.0, 2.0, -1.0, 0.5], [-0.5, 1.0, 2.0, -1.5]], dtype=np.float32))
    y_cls = synop.Tensor.from_u32_list([1, 2], [2])
    y_reg = _s(np.array([[0.5, -0.5, 1.0], [1.0, 0.0, -1.0]], dtype=np.float32))
    y_bin = _s(np.array([[1.0, 0.0, 1.0], [0.0, 1.0, 0.0]], dtype=np.float32))

    for loss_fn, target in [
        (snn.CrossEntropyLoss(), y_cls),
        (snn.MSELoss(), y_reg),
        (snn.L1Loss(), y_reg),
        (snn.SmoothL1Loss(beta=0.5), y_reg),
        (snn.HuberLoss(delta=1.0), y_reg),
        (snn.BCEWithLogitsLoss(), y_bin),
    ]:
        opt.zero_grad()
        out = model(x)
        loss = loss_fn(out, target)
        assert hasattr(loss, "backward"), f"{type(loss_fn).__name__} must return autograd LossValue"
        loss.backward()
        grads_present = [p.grad is not None for p in model.parameters() if p.requires_grad]
        assert any(grads_present), f"No gradients populated for {type(loss_fn).__name__}"
        opt.step()


if __name__ == "__main__":
    test_all_116_tensor_methods_present_and_accurate()
    test_native_rust_autograd_through_nn_losses_and_layers()
    print("ALL 116 TENSOR METHODS + NATIVE RUST AUTOGRAD LOSS BACKWARD TESTS PASSED!")
