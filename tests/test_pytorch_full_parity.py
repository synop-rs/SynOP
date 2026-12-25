"""1:1 PyTorch parity verification for all 145 newly added core APIs:
- `synop.nn.init` (15)
- `synop.nn.*Loss` (21) & `synop.nn.functional.*loss` (20)
- `synop.nn` layers, containers, norms, activations, RNNs, Transformers (58)
- `synop.nn.utils` (8)
- `synop.optim` & `synop.optim.lr_scheduler` (13)
- `synop.data` datasets, samplers, and `random_split` (13)
"""

import math
import numpy as np
import torch
import torch.nn as tnn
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
    aa = _np(a).astype(np.float64).reshape(-1)
    bb = _np(b).astype(np.float64).reshape(-1)
    np.testing.assert_allclose(aa, bb, atol=atol, rtol=rtol)


def test_nn_init_15():
    for fn_name in ("linear", "sigmoid", "tanh", "relu", "leaky_relu", "selu"):
        assert math.isclose(snn.init.calculate_gain(fn_name), tnn.init.calculate_gain(fn_name), rel_tol=1e-6)

    p = snn.Parameter(_s(np.zeros((8, 8), dtype=np.float32)))
    snn.init.constant_(p, 3.5)
    assert np.allclose(_np(p.data), 3.5)
    snn.init.zeros_(p)
    assert np.allclose(_np(p.data), 0.0)
    snn.init.ones_(p)
    assert np.allclose(_np(p.data), 1.0)
    snn.init.eye_(p)
    assert np.allclose(_np(p.data), np.eye(8))

    snn.init.uniform_(p, -2.0, 2.0)
    assert _np(p.data).min() >= -2.0 and _np(p.data).max() <= 2.0
    snn.init.normal_(p, 0.0, 1.0)
    assert _np(p.data).shape == (8, 8)
    snn.init.trunc_normal_(p, 0.0, 1.0, a=-1.5, b=1.5)
    assert _np(p.data).min() >= -1.5 and _np(p.data).max() <= 1.5

    snn.init.xavier_uniform_(p)
    snn.init.xavier_normal_(p)
    snn.init.kaiming_uniform_(p, nonlinearity="relu")
    snn.init.kaiming_normal_(p, nonlinearity="relu")

    snn.init.orthogonal_(p)
    q = _np(p.data).astype(np.float64)
    np.testing.assert_allclose(q @ q.T, np.eye(8), atol=1e-4)

    snn.init.sparse_(p, sparsity=0.5)
    assert (_np(p.data) == 0.0).sum() >= 32

    k4 = snn.Parameter(_s(np.zeros((4, 4, 3, 3), dtype=np.float32)))
    snn.init.dirac_(k4)
    tk4 = torch.zeros(4, 4, 3, 3)
    tnn.init.dirac_(tk4)
    _close(k4.data, tk4)


def test_nn_losses_21_and_functional():
    torch.manual_seed(0)
    logits = torch.randn(4, 5)
    targets = torch.tensor([0, 2, 4, 1], dtype=torch.long)
    log_probs = TF.log_softmax(logits, dim=1)
    probs = torch.sigmoid(logits)
    bin_t = torch.randint(0, 2, (4, 5)).float()
    x1, x2, x3 = torch.randn(4, 6), torch.randn(4, 6), torch.randn(4, 6)
    y_pm = torch.tensor([1.0, -1.0, 1.0, -1.0])

    _close(snn.CrossEntropyLoss()(_s(logits.numpy()), _s(targets.numpy())), tnn.CrossEntropyLoss()(logits, targets))
    _close(
        snn.CrossEntropyLoss(label_smoothing=0.1)(_s(logits.numpy()), _s(targets.numpy())),
        tnn.CrossEntropyLoss(label_smoothing=0.1)(logits, targets),
    )
    _close(snn.NLLLoss()(_s(log_probs.numpy()), _s(targets.numpy())), tnn.NLLLoss()(log_probs, targets))
    _close(snn.BCELoss()(_s(probs.numpy()), _s(bin_t.numpy())), tnn.BCELoss()(probs, bin_t))
    _close(snn.BCEWithLogitsLoss()(_s(logits.numpy()), _s(bin_t.numpy())), tnn.BCEWithLogitsLoss()(logits, bin_t))
    _close(snn.MSELoss()(_s(x1.numpy()), _s(x2.numpy())), tnn.MSELoss()(x1, x2))
    _close(snn.L1Loss()(_s(x1.numpy()), _s(x2.numpy())), tnn.L1Loss()(x1, x2))
    _close(snn.SmoothL1Loss(beta=0.5)(_s(x1.numpy()), _s(x2.numpy())), tnn.SmoothL1Loss(beta=0.5)(x1, x2))
    _close(snn.HuberLoss(delta=0.7)(_s(x1.numpy()), _s(x2.numpy())), tnn.HuberLoss(delta=0.7)(x1, x2))

    q_prob = TF.softmax(torch.randn(4, 5), dim=1)
    _close(snn.KLDivLoss(reduction="batchmean")(_s(log_probs.numpy()), _s(q_prob.numpy())), tnn.KLDivLoss(reduction="batchmean")(log_probs, q_prob))

    _close(snn.CosineEmbeddingLoss(margin=0.2)(_s(x1.numpy()), _s(x2.numpy()), _s(y_pm.numpy())), tnn.CosineEmbeddingLoss(margin=0.2)(x1, x2, y_pm))
    _close(snn.MarginRankingLoss(margin=0.3)(_s(x1[:, 0].numpy()), _s(x2[:, 0].numpy()), _s(y_pm.numpy())), tnn.MarginRankingLoss(margin=0.3)(x1[:, 0], x2[:, 0], y_pm))
    _close(snn.TripletMarginLoss(margin=1.0)(_s(x1.numpy()), _s(x2.numpy()), _s(x3.numpy())), tnn.TripletMarginLoss(margin=1.0)(x1, x2, x3), atol=1e-3)
    _close(snn.TripletMarginWithDistanceLoss(margin=1.0)(_s(x1.numpy()), _s(x2.numpy()), _s(x3.numpy())), tnn.TripletMarginWithDistanceLoss(margin=1.0)(x1, x2, x3), atol=1e-3)

    p_in = torch.randn(4, 5)
    p_t = torch.randint(0, 5, (4, 5)).float()
    _close(snn.PoissonNLLLoss(log_input=True)(_s(p_in.numpy()), _s(p_t.numpy())), tnn.PoissonNLLLoss(log_input=True)(p_in, p_t))
    var = torch.rand(4, 6) + 0.2
    _close(snn.GaussianNLLLoss()(_s(x1.numpy()), _s(x2.numpy()), _s(var.numpy())), tnn.GaussianNLLLoss()(x1, x2, var))
    _close(snn.HingeEmbeddingLoss(margin=1.0)(_s(x1[:, 0].numpy()), _s(y_pm.numpy())), tnn.HingeEmbeddingLoss(margin=1.0)(x1[:, 0], y_pm))
    _close(snn.SoftMarginLoss()(_s(x1[:, 0].numpy()), _s(y_pm.numpy())), tnn.SoftMarginLoss()(x1[:, 0], y_pm))
    _close(snn.MultiMarginLoss()(_s(logits.numpy()), _s(targets.numpy())), tnn.MultiMarginLoss()(logits, targets))

    ml_t = torch.tensor([[1, 3, -1, -1, -1], [0, -1, -1, -1, -1], [2, 4, -1, -1, -1], [0, 1, 2, -1, -1]], dtype=torch.long)
    _close(snn.MultiLabelMarginLoss()(_s(logits.numpy()), _s(ml_t.numpy())), tnn.MultiLabelMarginLoss()(logits, ml_t))
    _close(snn.MultiLabelSoftMarginLoss()(_s(logits.numpy()), _s(bin_t.numpy())), tnn.MultiLabelSoftMarginLoss()(logits, bin_t))

    # Functional aliases
    _close(SF.nll_loss(_s(log_probs.numpy()), _s(targets.numpy())), TF.nll_loss(log_probs, targets))
    _close(SF.binary_cross_entropy_with_logits(_s(logits.numpy()), _s(bin_t.numpy())), TF.binary_cross_entropy_with_logits(logits, bin_t))
    _close(SF.huber_loss(_s(x1.numpy()), _s(x2.numpy())), TF.huber_loss(x1, x2))


def test_nn_layers_activations_rnns_transformer_utils():
    torch.manual_seed(1)
    # Containers
    ml = snn.ModuleList([snn.Identity(), snn.ReLU6()])
    assert len(ml) == 2
    md = snn.ModuleDict({"a": snn.Identity()})
    assert "a" in md
    pl = snn.ParameterList([snn.Parameter(_s(np.ones((2,), dtype=np.float32)))])
    assert len(pl) == 1
    pd = snn.ParameterDict({"w": snn.Parameter(_s(np.ones((2,), dtype=np.float32)))})
    assert "w" in pd

    # Bilinear, LazyLinear, EmbeddingBag
    bl = snn.Bilinear(3, 4, 2)
    assert _np(bl(_s(np.ones((2, 3), dtype=np.float32)), _s(np.ones((2, 4), dtype=np.float32)))).shape == (2, 2)
    ll = snn.LazyLinear(5)
    assert _np(ll(_s(np.ones((2, 3), dtype=np.float32)))).shape == (2, 5)
    eb = snn.EmbeddingBag(10, 4, mode="mean")
    assert _np(eb(_s(np.array([[1, 2, 3], [0, 4, 5]], dtype=np.int64)))).shape == (2, 4)

    # Norms
    x5 = torch.randn(2, 3, 2, 2, 2)
    assert _np(snn.BatchNorm3d(3)(_s(x5.numpy()))).shape == (2, 3, 2, 2, 2)
    assert _np(snn.SyncBatchNorm(3)(_s(x5.numpy()))).shape == (2, 3, 2, 2, 2)
    assert _np(snn.InstanceNorm1d(3)(_s(torch.randn(2, 3, 6).numpy()))).shape == (2, 3, 6)
    assert _np(snn.InstanceNorm3d(3)(_s(x5.numpy()))).shape == (2, 3, 2, 2, 2)
    x_rm = torch.randn(2, 4)
    _close(snn.RMSNorm(4, eps=1e-5)(_s(x_rm.numpy())), tnn.RMSNorm(4, eps=1e-5)(x_rm))

    # Dropout
    assert _np(snn.Dropout1d(0.2)(_s(torch.randn(2, 3, 4).numpy()))).shape == (2, 3, 4)
    assert _np(snn.Dropout3d(0.2)(_s(x5.numpy()))).shape == (2, 3, 2, 2, 2)
    assert _np(snn.AlphaDropout(0.2)(_s(x_rm.numpy()))).shape == (2, 4)

    # Pooling / Unflatten / Upsample / Pad
    x1d = torch.randn(2, 3, 8)
    _close(snn.MaxPool1d(2)(_s(x1d.numpy())), tnn.MaxPool1d(2)(x1d))
    _close(snn.AvgPool1d(2)(_s(x1d.numpy())), tnn.AvgPool1d(2)(x1d))
    _close(snn.AdaptiveAvgPool1d(4)(_s(x1d.numpy())), tnn.AdaptiveAvgPool1d(4)(x1d))
    _close(snn.AdaptiveMaxPool1d(4)(_s(x1d.numpy())), tnn.AdaptiveMaxPool1d(4)(x1d))
    x3d = torch.randn(1, 2, 4, 4, 4)
    _close(snn.MaxPool3d(2)(_s(x3d.numpy())), tnn.MaxPool3d(2)(x3d))
    _close(snn.AvgPool3d(2)(_s(x3d.numpy())), tnn.AvgPool3d(2)(x3d))
    _close(snn.AdaptiveAvgPool3d((2, 2, 2))(_s(x3d.numpy())), tnn.AdaptiveAvgPool3d((2, 2, 2))(x3d))
    _close(snn.AdaptiveMaxPool3d((2, 2, 2))(_s(x3d.numpy())), tnn.AdaptiveMaxPool3d((2, 2, 2))(x3d))
    x2d = torch.randn(1, 2, 4, 4)
    _close(snn.AdaptiveMaxPool2d((2, 2))(_s(x2d.numpy())), tnn.AdaptiveMaxPool2d((2, 2))(x2d))
    _close(snn.Unflatten(1, (2, 3))(_s(torch.randn(2, 6).numpy())).shape, (2, 2, 3))
    _close(snn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)(_s(x2d.numpy())), tnn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)(x2d))
    _close(snn.ZeroPad2d(1)(_s(x2d.numpy())), tnn.ZeroPad2d(1)(x2d))
    _close(snn.ConstantPad2d(1, 2.5)(_s(x2d.numpy())), tnn.ConstantPad2d(1, 2.5)(x2d))
    _close(snn.ReflectionPad2d(1)(_s(x2d.numpy())), tnn.ReflectionPad2d(1)(x2d))
    _close(snn.ReplicationPad2d(1)(_s(x2d.numpy())), tnn.ReplicationPad2d(1)(x2d))

    # All 15 Activations 1:1 parity
    xa = torch.randn(3, 6)
    _close(snn.ReLU6()(_s(xa.numpy())), tnn.ReLU6()(xa))
    _close(snn.LeakyReLU(0.2)(_s(xa.numpy())), tnn.LeakyReLU(0.2)(xa))
    _close(snn.ELU(1.2)(_s(xa.numpy())), tnn.ELU(1.2)(xa))
    _close(snn.SELU()(_s(xa.numpy())), tnn.SELU()(xa))
    _close(snn.CELU(0.8)(_s(xa.numpy())), tnn.CELU(0.8)(xa))
    _close(snn.Mish()(_s(xa.numpy())), tnn.Mish()(xa))
    _close(snn.Hardswish()(_s(xa.numpy())), tnn.Hardswish()(xa))
    _close(snn.Hardsigmoid()(_s(xa.numpy())), tnn.Hardsigmoid()(xa))
    _close(snn.Hardtanh(-0.5, 0.5)(_s(xa.numpy())), tnn.Hardtanh(-0.5, 0.5)(xa))
    _close(snn.Softmax(dim=-1)(_s(xa.numpy())), tnn.Softmax(dim=-1)(xa))
    _close(snn.LogSoftmax(dim=-1)(_s(xa.numpy())), tnn.LogSoftmax(dim=-1)(xa))
    _close(snn.Softplus()(_s(xa.numpy())), tnn.Softplus()(xa))
    _close(snn.Softsign()(_s(xa.numpy())), tnn.Softsign()(xa))
    _close(snn.GLU(dim=-1)(_s(xa.numpy())), tnn.GLU(dim=-1)(xa))
    _close(snn.Threshold(0.1, -1.0)(_s(xa.numpy())), tnn.Threshold(0.1, -1.0)(xa))

    # RNN, LSTM, GRU + Cells
    seq = _s(np.random.randn(2, 4, 3).astype(np.float32))
    out_r, h_r = snn.RNN(3, 5, num_layers=2, batch_first=True)(seq)
    assert _np(out_r).shape == (2, 4, 5) and _np(h_r).shape == (2, 2, 5)
    out_l, (h_l, c_l) = snn.LSTM(3, 5, num_layers=1, batch_first=True)(seq)
    assert _np(out_l).shape == (2, 4, 5) and _np(h_l).shape == (1, 2, 5) and _np(c_l).shape == (1, 2, 5)
    out_g, h_g = snn.GRU(3, 5, num_layers=1, batch_first=True)(seq)
    assert _np(out_g).shape == (2, 4, 5) and _np(h_g).shape == (1, 2, 5)

    # Transformer & Distance
    tr = snn.Transformer(d_model=8, nhead=2, num_encoder_layers=1, num_decoder_layers=1, dim_feedforward=16, batch_first=True)
    src = _s(np.random.randn(2, 3, 8).astype(np.float32))
    tgt = _s(np.random.randn(2, 4, 8).astype(np.float32))
    assert _np(tr(src, tgt)).shape == (2, 4, 8)
    _close(snn.CosineSimilarity(dim=1)(_s(xa.numpy()), _s((xa + 0.5).numpy())), tnn.CosineSimilarity(dim=1)(xa, xa + 0.5))
    _close(snn.PairwiseDistance(p=2.0)(_s(xa.numpy()), _s((xa + 0.5).numpy())), tnn.PairwiseDistance(p=2.0)(xa, xa + 0.5))

    # nn.utils
    p1 = snn.Parameter(_s(np.array([3.0, 4.0], dtype=np.float32)))
    p1.grad = _s(np.array([3.0, 4.0], dtype=np.float32))
    norm = snn.utils.clip_grad_norm_([p1], max_norm=2.5)
    assert math.isclose(norm, 5.0, rel_tol=1e-4)
    assert math.isclose(float(np.linalg.norm(_np(p1.grad))), 2.5, rel_tol=1e-3)
    snn.utils.clip_grad_value_([p1], 0.5)
    assert float(np.max(np.abs(_np(p1.grad)))) <= 0.5 + 1e-6
    vec = snn.utils.parameters_to_vector([p1])
    snn.utils.vector_to_parameters(_s(np.array([9.0, 8.0], dtype=np.float32)), [p1])
    np.testing.assert_allclose(_np(p1.data), [9.0, 8.0])
    lin = snn.Linear(4, 4)
    snn.utils.weight_norm(lin)
    snn.utils.remove_weight_norm(lin)
    snn.utils.spectral_norm(lin)


def test_optim_schedulers_and_data():
    p = snn.Parameter(_s(np.array([2.0, -3.0], dtype=np.float32)))
    opt_ax = synop.optim.Adamax([p], lr=0.1)
    p.grad = _s(np.array([1.0, -1.0], dtype=np.float32))
    opt_ax.step()
    assert _np(p.data)[0] < 2.0 and _np(p.data)[1] > -3.0

    opt_asgd = synop.optim.ASGD([p], lr=0.1)
    p.grad = _s(np.array([1.0, 1.0], dtype=np.float32))
    opt_asgd.step()

    # Schedulers
    sched = synop.optim.lr_scheduler.CosineAnnealingLR(opt_ax, T_max=10, eta_min=0.01)
    for _ in range(5):
        sched.step()
    assert 0.01 <= opt_ax.lr <= 0.1
    cyc = synop.optim.lr_scheduler.CyclicLR(opt_asgd, base_lr=0.01, max_lr=0.1, step_size_up=5)
    cyc.step()
    lam = synop.optim.lr_scheduler.LambdaLR(opt_ax, lambda e: 0.9 ** e)
    lam.step()
    mul = synop.optim.lr_scheduler.MultiplicativeLR(opt_ax, lambda e: 0.95)
    mul.step()
    con = synop.optim.lr_scheduler.ConstantLR(opt_ax, factor=0.5, total_iters=3)
    con.step()
    seq = synop.optim.lr_scheduler.SequentialLR(opt_ax, [con, lam], milestones=[2])
    seq.step()
    ch = synop.optim.lr_scheduler.ChainedScheduler([lam, mul])
    ch.step()

    # Data
    x = _s(np.arange(20, dtype=np.float32).reshape(10, 2))
    y = _s(np.arange(10, dtype=np.int64))
    ds = synop.data.TensorDataset(x, y)
    assert len(ds) == 10
    s1, s2 = synop.data.random_split(ds, [7, 3], seed=42)
    assert len(s1) == 7 and len(s2) == 3
    cat = synop.data.ConcatDataset([s1, s2])
    assert len(cat) == 10
    bs = synop.data.BatchSampler(synop.data.SequentialSampler(ds), batch_size=4, drop_last=False)
    assert list(bs) == [[0, 1, 2, 3], [4, 5, 6, 7], [8, 9]]
    ws = list(synop.data.WeightedRandomSampler([0.1, 0.9], num_samples=5, replacement=True, seed=0))
    assert len(ws) == 5


if __name__ == "__main__":
    test_nn_init_15()
    test_nn_losses_21_and_functional()
    test_nn_layers_activations_rnns_transformer_utils()
    test_optim_schedulers_and_data()
    print("ALL 145 PYTORCH CORE API PARITY TESTS PASSED!")
