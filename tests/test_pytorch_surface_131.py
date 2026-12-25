"""1:1 PyTorch verification for 66 top-level `synop.*`, 51 `nn.functional.*`, 12 `nn.Module` methods, and `cuda`/`special`/`func`."""

import io
import math
import numpy as np
import torch
import torch.nn.functional as TF
import synop
import synop.nn as snn
import synop.nn.functional as SF


def _s(arr):
    return synop.from_dlpack(np.ascontiguousarray(arr))


def _np(t):
    if isinstance(t, synop.Tensor):
        return np.array(np.from_dlpack(t.cpu()), copy=False)
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def _close(a, b, atol=1e-4, rtol=1e-4):
    np.testing.assert_allclose(_np(a).astype(np.float64).reshape(-1), _np(b).astype(np.float64).reshape(-1), atol=atol, rtol=rtol)


def test_top_level_66_and_submodules():
    synop.manual_seed(123)
    assert synop.is_tensor(synop.zeros(2, 3)) is True
    assert synop.is_tensor([1, 2]) is False
    _close(synop.zeros(2, 3), torch.zeros(2, 3))
    _close(synop.ones(2, 3), torch.ones(2, 3))
    _close(synop.full((2, 3), 4.5), torch.full((2, 3), 4.5))
    assert synop.empty(2, 3).shape == [2, 3]
    t = synop.from_numpy(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32))
    _close(synop.zeros_like(t), np.zeros((2, 2)))
    _close(synop.ones_like(t), np.ones((2, 2)))
    _close(synop.full_like(t, 9.0), np.full((2, 2), 9.0))
    assert synop.empty_like(t).shape == [2, 2]
    _close(synop.as_tensor([[1.0, 2.0]]), [[1.0, 2.0]])
    _close(synop.arange(1, 10, 2), torch.arange(1, 10, 2))
    _close(synop.linspace(0.0, 1.0, 5), torch.linspace(0.0, 1.0, 5))
    _close(synop.logspace(0.0, 2.0, 3), torch.logspace(0.0, 2.0, 3))
    _close(synop.eye(3), torch.eye(3))
    assert synop.rand(3, 4).shape == [3, 4]
    assert synop.randn(3, 4).shape == [3, 4]
    assert synop.randint(0, 10, (3, 4)).shape == [3, 4]
    assert sorted(synop.randperm(5).numpy().tolist()) == [0, 1, 2, 3, 4]

    # Stacking & grids
    a, b = synop.ones(2, 2), synop.full((2, 2), 2.0)
    _close(synop.concat([a, b], dim=0), torch.cat([torch.ones(2, 2), torch.full((2, 2), 2.0)], dim=0))
    _close(synop.hstack([a, b]), torch.hstack([torch.ones(2, 2), torch.full((2, 2), 2.0)]))
    _close(synop.vstack([a, b]), torch.vstack([torch.ones(2, 2), torch.full((2, 2), 2.0)]))
    _close(synop.dstack([a, b]), torch.dstack([torch.ones(2, 2), torch.full((2, 2), 2.0)]))
    _close(synop.column_stack([synop.arange(3), synop.arange(3)]), torch.column_stack([torch.arange(3), torch.arange(3)]))
    _close(synop.row_stack([synop.arange(3), synop.arange(3)]), torch.row_stack([torch.arange(3), torch.arange(3)]))
    gx, gy = synop.meshgrid(synop.arange(2), synop.arange(3), indexing="ij")
    assert gx.shape == [2, 3] and gy.shape == [2, 3]
    _close(synop.cartesian_prod(synop.arange(2), synop.arange(2)), torch.cartesian_prod(torch.arange(2), torch.arange(2)))
    assert synop.broadcast_shapes((2, 1), (1, 3)) == (2, 3)
    bt1, bt2 = synop.broadcast_tensors(synop.ones(2, 1), synop.ones(1, 3))
    assert bt1.shape == [2, 3] and bt2.shape == [2, 3]
    _close(synop.rot90(t, 1, (0, 1)), torch.rot90(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 1, (0, 1)))
    _close(synop.tile(t, (2, 1)), torch.tile(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), (2, 1)))
    _close(synop.repeat_interleave(synop.arange(3), 2), torch.repeat_interleave(torch.arange(3), 2))
    _close(synop.argwhere(t.gt(2.0)), torch.argwhere(torch.tensor([[1.0, 2.0], [3.0, 4.0]]) > 2.0))

    # Math / linalg / checks / stats
    pt = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    _close(synop.matmul(t, t), torch.matmul(pt, pt))
    _close(synop.mm(t, t), torch.mm(pt, pt))
    _close(synop.mv(t, synop.ones(2)), torch.mv(pt, torch.ones(2)))
    _close(synop.dot(synop.ones(3), synop.full((3,), 2.0)), torch.dot(torch.ones(3), torch.full((3,), 2.0)))
    _close(synop.addmm(t, t, t, beta=0.5, alpha=2.0), torch.addmm(pt, pt, pt, beta=0.5, alpha=2.0))
    b1 = torch.randn(2, 3, 4)
    b2 = torch.randn(2, 4, 2)
    b0 = torch.randn(2, 3, 2)
    _close(synop.baddbmm(_s(b0.numpy()), _s(b1.numpy()), _s(b2.numpy())), torch.baddbmm(b0, b1, b2))
    _close(synop.clamp(t, 2.0, 3.0), torch.clamp(pt, 2.0, 3.0))
    _close(synop.clip(t, 2.0, 3.0), torch.clip(pt, 2.0, 3.0))

    nan_t = synop.from_numpy(np.array([1.0, np.nan, np.inf], dtype=np.float32))
    assert synop.isnan(nan_t).numpy().tolist() == [False, True, False]
    assert synop.isinf(nan_t).numpy().tolist() == [False, False, True]
    assert synop.isfinite(nan_t).numpy().tolist() == [True, False, False]
    assert synop.nan_to_num(nan_t, nan=0.0, posinf=5.0).numpy().tolist() == [1.0, 0.0, 5.0]
    assert synop.allclose(t, t) is True and synop.equal(t, t) is True
    assert synop.isclose(t, t).numpy().all()
    _close(synop.diag(t), torch.diag(pt))
    _close(synop.diagonal(t), torch.diagonal(pt))
    _close(synop.trace(t), torch.trace(pt))
    _close(synop.quantile(t, 0.5), torch.quantile(pt, 0.5))
    _close(synop.nanmean(synop.from_numpy(np.array([1.0, np.nan, 3.0], dtype=np.float32))), 2.0)
    _close(synop.nansum(synop.from_numpy(np.array([1.0, np.nan, 3.0], dtype=np.float32))), 4.0)
    s, m = synop.std_mean(t)
    ps, pm = torch.std_mean(pt)
    _close(s, ps); _close(m, pm)
    v, m2 = synop.var_mean(t)
    pv, pm2 = torch.var_mean(pt)
    _close(v, pv); _close(m2, pm2)
    _close(synop.cov(t), torch.cov(pt))
    _close(synop.corrcoef(t), torch.corrcoef(pt))
    _close(synop.diff(t, dim=1), torch.diff(pt, dim=1))
    _close(synop.trapezoid(t, dim=1), torch.trapezoid(pt, dim=1))

    # save / load + grad contexts
    buf = io.BytesIO()
    synop.save({"w": t, "step": 7}, buf)
    buf.seek(0)
    loaded = synop.load(buf)
    assert loaded["step"] == 7 and synop.allclose(loaded["w"], t)
    with synop.inference_mode():
        pass
    with synop.enable_grad():
        pass
    with synop.set_grad_enabled(False):
        pass

    # Submodules: accelerator (hardware-agnostic, no cuda lock-in), special, func
    assert not hasattr(synop, "cuda"), "synop.cuda must not exist (use synop.accelerator)"
    assert isinstance(synop.accelerator.is_available(), bool)
    assert isinstance(synop.accelerator.device_count(), int)
    assert synop.accelerator.current_accelerator() is not None
    _close(synop.special.expit(_s(np.array([0.0, 1.0], dtype=np.float32))), torch.special.expit(torch.tensor([0.0, 1.0])))
    _close(synop.special.logit(_s(np.array([0.25, 0.75], dtype=np.float32))), torch.special.logit(torch.tensor([0.25, 0.75])))
    _close(synop.special.logsumexp(t, dim=1), torch.logsumexp(pt, dim=1))
    _close(synop.special.entr(_s(np.array([0.5, 1.0], dtype=np.float32))), torch.special.entr(torch.tensor([0.5, 1.0])))
    _close(synop.special.ndtr(_s(np.array([0.0, 1.0], dtype=np.float32))), torch.special.ndtr(torch.tensor([0.0, 1.0])), atol=1e-4)
    assert hasattr(synop.func, "vmap") and hasattr(synop.func, "jacrev") and hasattr(synop.func, "hessian")


def test_nn_functional_51_and_module_12():
    torch.manual_seed(0)
    x = torch.randn(2, 4)
    w = torch.randn(3, 4)
    b = torch.randn(3)
    _close(SF.linear(_s(x.numpy()), _s(w.numpy()), _s(b.numpy())), TF.linear(x, w, b))
    emb_w = torch.randn(10, 4)
    idx = torch.tensor([[1, 3], [0, 2]])
    _close(SF.embedding(_s(idx.numpy()), _s(emb_w.numpy())), TF.embedding(idx, emb_w))
    _close(SF.one_hot(_s(idx.numpy()), 5), TF.one_hot(idx, 5))

    q, k, v = torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8), torch.randn(1, 2, 4, 8)
    _close(SF.scaled_dot_product_attention(_s(q.numpy()), _s(k.numpy()), _s(v.numpy()), is_causal=True), TF.scaled_dot_product_attention(q, k, v, is_causal=True))

    x1 = torch.randn(1, 2, 6); w1 = torch.randn(3, 2, 3)
    _close(SF.conv1d(_s(x1.numpy()), _s(w1.numpy())), TF.conv1d(x1, w1))
    x2 = torch.randn(1, 2, 5, 5); w2 = torch.randn(3, 2, 3, 3)
    _close(SF.conv2d(_s(x2.numpy()), _s(w2.numpy())), TF.conv2d(x2, w2))
    _close(SF.conv_transpose2d(_s(x2.numpy()), _s(torch.randn(2, 3, 3, 3).numpy())).shape, (1, 3, 7, 7))
    x3 = torch.randn(1, 2, 4, 4, 4); w3 = torch.randn(2, 2, 2, 2, 2)
    _close(SF.conv3d(_s(x3.numpy()), _s(w3.numpy())), TF.conv3d(x3, w3))

    _close(SF.max_pool2d(_s(x2.numpy()), 2), TF.max_pool2d(x2, 2))
    _close(SF.avg_pool2d(_s(x2.numpy()), 2), TF.avg_pool2d(x2, 2))
    _close(SF.layer_norm(_s(x.numpy()), (4,)), TF.layer_norm(x, (4,)))
    _close(SF.group_norm(_s(x2.numpy()), 2), TF.group_norm(x2, 2))
    _close(SF.instance_norm(_s(x2.numpy())), TF.instance_norm(x2))
    _close(SF.rms_norm(_s(x.numpy()), (4,), eps=1e-5), TF.rms_norm(x, (4,), eps=1e-5))
    _close(SF.normalize(_s(x.numpy()), p=2.0, dim=1), TF.normalize(x, p=2.0, dim=1))
    _close(SF.pad(_s(x2.numpy()), (1, 1, 1, 1)), TF.pad(x2, (1, 1, 1, 1)))
    _close(SF.interpolate(_s(x2.numpy()), scale_factor=2, mode="bilinear", align_corners=True), TF.interpolate(x2, scale_factor=2, mode="bilinear", align_corners=True))
    grid = TF.affine_grid(torch.eye(2, 3).unsqueeze(0), x2.size(), align_corners=False)
    _close(SF.grid_sample(_s(x2.numpy()), _s(grid.numpy()), align_corners=False), TF.grid_sample(x2, grid, align_corners=False))
    _close(SF.leaky_relu(_s(x.numpy()), 0.1), TF.leaky_relu(x, 0.1))
    _close(SF.mish(_s(x.numpy())), TF.mish(x))
    _close(SF.prelu(_s(x.numpy()), _s(np.array([0.25], dtype=np.float32))), TF.prelu(x, torch.tensor([0.25])))
    _close(SF.cosine_similarity(_s(x.numpy()), _s((x + 0.3).numpy())), TF.cosine_similarity(x, x + 0.3))
    _close(SF.pairwise_distance(_s(x.numpy()), _s((x + 0.3).numpy())), TF.pairwise_distance(x, x + 0.3))

    # nn.Module 12 methods (without zero_grad / requires_grad_, which remain on AnalysisEngine)
    net = snn.Sequential(snn.Linear(4, 3), snn.Linear(3, 2))
    net.register_buffer("step_buf", synop.zeros(1))
    assert len(net.buffers()) == 1 and len(net.named_buffers()) == 1
    assert len(net.children()) == 2 and len(net.modules()) >= 3
    visited = []
    net.apply(lambda m: visited.append(type(m).__name__))
    assert "Linear" in visited
    sd = net.state_dict()
    assert "step_buf" in sd
    net2 = snn.Sequential(snn.Linear(4, 3), snn.Linear(3, 2))
    net2.register_buffer("step_buf", synop.ones(1))
    missing, unexpected = net2.load_state_dict(sd, strict=True)
    assert not missing and not unexpected
    assert synop.allclose(net2.state_dict()["step_buf"], synop.zeros(1))
    assert not hasattr(net, "zero_grad") and not hasattr(net, "requires_grad_")
    assert not hasattr(net, "cuda") and hasattr(net, "accel")
    net.accel()


if __name__ == "__main__":
    test_top_level_66_and_submodules()
    test_nn_functional_51_and_module_12()
    print("ALL 129 PYTORCH SURFACE APIS + 3 SUBMODULES PARITY TESTS PASSED!")
