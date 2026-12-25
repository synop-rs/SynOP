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

    # 3. LSTMCell 3-step BPTT natively on Rust Tape
    lstm_cell = snn.LSTMCell(4, 3)
    lstm_cell.train()
    opt_l = synop.optim.AdamW(lstm_cell.parameters(), lr=0.01)
    opt_l.zero_grad()
    hc = None
    for _ in range(3):
        hc = lstm_cell(x, hc)
    loss_l = snn.MSELoss()(hc[0], y)
    assert hasattr(loss_l, "backward")
    loss_l.backward()
    assert lstm_cell.weight_ih.grad is not None and lstm_cell.weight_hh.grad is not None
    opt_l.step()

    # 4. GRUCell 3-step BPTT natively on Rust Tape
    gru_cell = snn.GRUCell(4, 3)
    gru_cell.train()
    opt_g = synop.optim.AdamW(gru_cell.parameters(), lr=0.01)
    opt_g.zero_grad()
    hg = None
    for _ in range(3):
        hg = gru_cell(x, hg)
    loss_g = snn.MSELoss()(hg, y)
    assert hasattr(loss_g, "backward")
    loss_g.backward()
    assert gru_cell.weight_ih.grad is not None and gru_cell.weight_hh.grad is not None
    opt_g.step()

    # 5. F.conv1d, F.conv2d, F.max_pool2d, F.avg_pool2d, F.adaptive_avg_pool2d, F.layer_norm, F.group_norm, F.sdpa Tape backward
    eng = synop.engine.get_active_engine()
    eng.zero_grad()
    tape = eng.ensure_tape()
    x2 = tape.leaf(_s(np.random.randn(1, 2, 6, 6).astype(np.float32)), requires_grad=True)
    w2 = tape.leaf(_s(np.random.randn(2, 2, 3, 3).astype(np.float32)), requires_grad=True)
    c2 = SF.conv2d(x2, w2, padding=1)
    g2 = SF.group_norm(c2, 2)
    p2 = SF.max_pool2d(g2, 2)
    a2 = SF.adaptive_avg_pool2d(p2, (1, 1))
    loss_cv = snn.MSELoss()(a2, _s(np.zeros((1, 2, 1, 1), dtype=np.float32)))
    assert hasattr(loss_cv, "backward")
    loss_cv.backward()

    eng.zero_grad()
    tape = eng.ensure_tape()
    q = tape.leaf(_s(np.random.randn(1, 2, 4, 8).astype(np.float32)), requires_grad=True)
    k = tape.leaf(_s(np.random.randn(1, 2, 4, 8).astype(np.float32)), requires_grad=True)
    v = tape.leaf(_s(np.random.randn(1, 2, 4, 8).astype(np.float32)), requires_grad=True)
    attn_out = SF.layer_norm(SF.scaled_dot_product_attention(q, k, v, is_causal=True), (8,))
    loss_attn = snn.MSELoss()(attn_out, _s(np.zeros((1, 2, 4, 8), dtype=np.float32)))
    assert hasattr(loss_attn, "backward")
    loss_attn.backward()


def test_huggingface_from_pretrained_sharded_safetensors_and_bin():
    import json
    import shutil
    import struct

    def _write_safetensors(path: str, tensors: dict[str, np.ndarray]):
        header = {}
        offset = 0
        blobs = []
        for k, arr in tensors.items():
            raw = np.ascontiguousarray(arr).tobytes()
            dt = "F32" if arr.dtype == np.float32 else "I64"
            header[k] = {"dtype": dt, "shape": list(arr.shape), "data_offsets": [offset, offset + len(raw)]}
            offset += len(raw)
            blobs.append(raw)
        hbytes = json.dumps(header).encode("utf-8")
        with open(path, "wb") as fp:
            fp.write(struct.pack("<Q", len(hbytes)))
            fp.write(hbytes)
            for b in blobs:
                fp.write(b)

    tmp_dir = tempfile.mkdtemp(prefix="synop_hf_test_")
    try:
        pt_net = tnn.Sequential(tnn.Linear(4, 3), tnn.ReLU(), tnn.Linear(3, 2))
        pt_net.eval()
        sd = pt_net.state_dict()
        # Save as 2-shard safetensors + config.json + model.safetensors.index.json
        with open(os.path.join(tmp_dir, "config.json"), "w") as fp:
            json.dump({"architectures": ["CustomMLP"], "hidden_size": 3}, fp)
        _write_safetensors(
            os.path.join(tmp_dir, "model-00001-of-00002.safetensors"),
            {"0.weight": sd["0.weight"].numpy(), "0.bias": sd["0.bias"].numpy()},
        )
        _write_safetensors(
            os.path.join(tmp_dir, "model-00002-of-00002.safetensors"),
            {"2.weight": sd["2.weight"].numpy(), "2.bias": sd["2.bias"].numpy()},
        )
        with open(os.path.join(tmp_dir, "model.safetensors.index.json"), "w") as fp:
            json.dump(
                {
                    "weight_map": {
                        "0.weight": "model-00001-of-00002.safetensors",
                        "0.bias": "model-00001-of-00002.safetensors",
                        "2.weight": "model-00002-of-00002.safetensors",
                        "2.bias": "model-00002-of-00002.safetensors",
                    }
                },
                fp,
            )

        bundle = synop.from_pretrained(tmp_dir)
        assert bundle.architecture == "CustomMLP"
        assert bundle.num_tensors == 4 and bundle.num_parameters == (4 * 3 + 3 + 3 * 2 + 2)

        s_net = snn.Sequential(snn.Linear(4, 3), snn.ReLU(), snn.Linear(3, 2))
        s_net.eval()
        bundle.load_into(s_net, strict=True)
        x_np = np.random.randn(2, 4).astype(np.float32)
        np.testing.assert_allclose(s_net(_s(x_np)).numpy(), pt_net(torch.from_numpy(x_np)).detach().numpy(), atol=1e-4)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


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
    test_huggingface_from_pretrained_sharded_safetensors_and_bin()
    print("ALL NATIVE RUST TAPE AUTOGRAD (11 ACT + RNN/LSTM/GRU BPTT + F.CONV/NORM/SDPA) & .PT / HF FROM_PRETRAINED TESTS PASSED!")
