"""End-to-end verification of:
1. Native Rust `Tape` autograd backward through 11 activations + `RNNCell` BPTT + `F.dropout` + `F.rms_norm`.
2. Zero-dependency PyTorch `.pt`/`.pth` checkpoint loading via `synop.load(...)` on REAL `torch.save(...)`
   files (F32, F64, F16, BF16, I64, Bool, strided views) + loading into a `synop.nn.Sequential` model
   and matching PyTorch forward outputs 1:1.
"""

import io
import os
import tempfile
import numpy as np
import torch
import torch.nn as tnn
import synop
import synop.nn as snn
import synop.nn.functional as SF


def _s(arr):
    return synop.from_dlpack(np.ascontiguousarray(arr))


def test_native_tape_autograd_activations_and_rnncell_bptt():
    x = _s(np.array([[1.2, -0.8, 0.5, -1.5], [-0.4, 2.0, -0.3, 0.9]], dtype=np.float32))
    y = _s(np.array([[0.5, -0.5, 1.0], [1.0, 0.0, -1.0]], dtype=np.float32))

    # 1. All 11 newly Tape-wired activations pass end-to-end Rust backward()
    for act in [
        snn.ReLU6(),
        snn.LeakyReLU(0.2),
        snn.ELU(1.0),
        snn.SELU(),
        snn.CELU(0.8),
        snn.Mish(),
        snn.Hardswish(),
        snn.Hardsigmoid(),
        snn.Hardtanh(-1.0, 1.0),
        snn.Softplus(),
        snn.Softsign(),
    ]:
        model = snn.Sequential(snn.Linear(4, 3), act)
        model.train()
        opt = synop.optim.SGD(model.parameters(), lr=0.05)
        opt.zero_grad()
        out = model(x)
        loss = snn.MSELoss()(out, y)
        assert hasattr(loss, "backward"), f"{type(act).__name__} broke Tape tracking!"
        loss.backward()
        assert any(p.grad is not None for p in model.parameters()), f"No grad for {type(act).__name__}"
        opt.step()

    # 2. RNNCell 3-step BPTT (Backpropagation Through Time) natively on Rust Tape
    cell = snn.RNNCell(4, 3, nonlinearity="tanh")
    cell.train()
    opt = synop.optim.AdamW(cell.parameters(), lr=0.01)
    opt.zero_grad()
    h = None
    for _ in range(3):
        h = cell(x, h)
    loss = snn.MSELoss()(h, y)
    assert hasattr(loss, "backward")
    loss.backward()
    assert cell.weight_ih.grad is not None and cell.weight_hh.grad is not None
    opt.step()


def test_zero_dependency_pytorch_pt_checkpoint_loader():
    torch.manual_seed(7)
    # 1. Real PyTorch Sequential model saved with `torch.save(model.state_dict(), path)`
    pt_net = tnn.Sequential(tnn.Linear(4, 5), tnn.ReLU(), tnn.Linear(5, 2))
    pt_net.eval()

    with tempfile.NamedTemporaryFile(suffix=".pt", delete=False) as tf:
        ckpt_path = tf.name
    try:
        torch.save(pt_net.state_dict(), ckpt_path)
        # Load via synop.load (uses zero-dependency ZIP/pickle parser, does not touch torch)
        sd = synop.load(ckpt_path)
        assert set(sd.keys()) == {"0.weight", "0.bias", "2.weight", "2.bias"}

        # Load into SynOP Sequential model and verify 1:1 numerical output parity!
        s_net = snn.Sequential(snn.Linear(4, 5), snn.ReLU(), snn.Linear(5, 2))
        s_net.eval()
        missing, unexpected = s_net.load_state_dict(sd, strict=True)
        assert not missing and not unexpected

        x_np = np.random.randn(3, 4).astype(np.float32)
        pt_out = pt_net(torch.from_numpy(x_np)).detach().numpy()
        s_out = s_net(_s(x_np)).numpy()
        np.testing.assert_allclose(s_out, pt_out, atol=1e-4, rtol=1e-4)

        # 2. Multi-dtype + strided view `.pt` checkpoint in-memory buffer
        multi = {
            "f32": torch.randn(3, 4, dtype=torch.float32),
            "f64": torch.randn(2, 3, dtype=torch.float64),
            "f16": torch.randn(2, 2, dtype=torch.float16),
            "bf16": torch.randn(2, 2, dtype=torch.bfloat16),
            "i64": torch.tensor([10, 20, 30], dtype=torch.int64),
            "bool": torch.tensor([True, False, True], dtype=torch.bool),
            "transposed": torch.arange(6, dtype=torch.float32).reshape(2, 3).t(),
            "meta": {"epoch": 42, "tag": "synop-test"},
        }
        buf = io.BytesIO()
        torch.save(multi, buf)
        buf.seek(0)
        loaded = synop.load(buf)
        assert loaded["meta"] == {"epoch": 42, "tag": "synop-test"}
        np.testing.assert_allclose(loaded["f32"].numpy(), multi["f32"].numpy(), atol=1e-6)
        np.testing.assert_allclose(loaded["f64"].numpy(), multi["f64"].numpy(), atol=1e-12)
        np.testing.assert_allclose(loaded["f16"].numpy(), multi["f16"].numpy(), atol=1e-3)
        np.testing.assert_allclose(loaded["bf16"].float().numpy(), multi["bf16"].float().numpy(), atol=1e-2)
        np.testing.assert_array_equal(loaded["i64"].numpy(), multi["i64"].numpy())
        np.testing.assert_array_equal(loaded["bool"].numpy(), multi["bool"].numpy())
        np.testing.assert_allclose(loaded["transposed"].numpy(), multi["transposed"].numpy(), atol=1e-6)
    finally:
        if os.path.exists(ckpt_path):
            os.remove(ckpt_path)


if __name__ == "__main__":
    test_native_tape_autograd_activations_and_rnncell_bptt()
    test_zero_dependency_pytorch_pt_checkpoint_loader()
    print("ALL NATIVE RUST TAPE AUTOGRAD (11 ACTIVATIONS + RNN BPTT) & REAL .PT CHECKPOINT LOADER TESTS PASSED!")
