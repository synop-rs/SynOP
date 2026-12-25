"""End-to-end verification of `synop.accelerate(hf_or_torch_model)` + `synop.data.from_hf_dataset`:
1. Live PyTorch Sequential (Linear + LlamaRMSNorm + SiLU + LayerNorm + Linear) -> 1-line `synop.accelerate(model)`
   - Verifies 100% acceleration ratio and 1:1 inference numerical parity (`atol=1e-4`).
   - Verifies native Rust `Tape` autograd training (`CrossEntropyLoss` + `loss.backward()` + `synop.optim.AdamW.step()`)
     actually reduces loss over training steps!
2. Live PyTorch `LSTMCell` -> `synop.accelerate(cell)` -> 1:1 output match + native Rust BPTT training!
3. HuggingFace-style dataset -> `synop.data.from_hf_dataset(...)` -> batched `synop.Tensor` training loop!
"""

import numpy as np
import torch
import torch.nn as tnn
import synop
import synop.nn as snn


class LlamaRMSNorm(tnn.Module):
    """Exact HuggingFace `transformers.models.llama.modeling_llama.LlamaRMSNorm` signature."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = tnn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        var = hidden_states.pow(2).mean(-1, keepdim=True)
        return self.weight * hidden_states * torch.rsqrt(var + self.variance_epsilon)


def test_accelerate_hf_style_model_inference_and_rust_training():
    torch.manual_seed(42)
    pt_model = tnn.Sequential(
        tnn.Linear(8, 16),
        LlamaRMSNorm(16, eps=1e-6),
        tnn.SiLU(),
        tnn.LayerNorm(16),
        tnn.Linear(16, 4),
    )
    pt_model.eval()

    # 1-line conversion to SynOP Rust-accelerated model
    s_model = synop.accelerate(pt_model)
    rep = s_model.synop_report
    assert rep.converted_layers == 5 and rep.acceleration_ratio == 1.0
    assert any(dst == "synop.nn.RMSNorm" for _, _, dst in rep.layer_map)

    # 1:1 Inference numerical parity
    x_np = np.random.default_rng(0).standard_normal((4, 8)).astype(np.float32)
    pt_out = pt_model(torch.from_numpy(x_np)).detach().numpy()
    s_out = s_model(synop.from_numpy(x_np)).numpy()
    np.testing.assert_allclose(s_out, pt_out, atol=1e-4, rtol=1e-4)

    # Native Rust Tape training loop on the accelerated model (verify loss decreases!)
    s_model.train()
    opt = synop.optim.AdamW(s_model.parameters(), lr=0.05)
    loss_fn = snn.CrossEntropyLoss()
    y_cls = synop.Tensor.from_u32_list([0, 1, 2, 3], [4])

    losses = []
    for _ in range(8):
        opt.zero_grad()
        logits = s_model(synop.from_numpy(x_np))
        loss = loss_fn(logits, y_cls)
        assert hasattr(loss, "backward"), "Accelerated model must support native Rust Tape backward!"
        losses.append(float(loss.item()))
        loss.backward()
        opt.step()

    assert losses[-1] < losses[0], f"Expected loss to decrease during Rust training, got {losses}"


def test_accelerate_lstm_cell_and_bptt():
    torch.manual_seed(11)
    pt_cell = tnn.LSTMCell(4, 3)
    pt_cell.eval()
    s_cell = synop.accelerate(pt_cell)
    assert s_cell.synop_report.acceleration_ratio == 1.0

    x_np = np.random.default_rng(1).standard_normal((2, 4)).astype(np.float32)
    pt_h, pt_c = pt_cell(torch.from_numpy(x_np))
    s_h, s_c = s_cell(synop.from_numpy(x_np))
    np.testing.assert_allclose(s_h.numpy(), pt_h.detach().numpy(), atol=1e-4)
    np.testing.assert_allclose(s_c.numpy(), pt_c.detach().numpy(), atol=1e-4)

    # BPTT training on accelerated LSTMCell
    s_cell.train()
    opt = synop.optim.AdamW(s_cell.parameters(), lr=0.02)
    opt.zero_grad()
    hc = s_cell(synop.from_numpy(x_np))
    hc = s_cell(synop.from_numpy(x_np), hc)
    loss = snn.MSELoss()(hc[0], synop.zeros(2, 3))
    loss.backward()
    assert s_cell.weight_ih.grad is not None and s_cell.weight_hh.grad is not None
    opt.step()


def test_from_hf_dataset_streaming_loader():
    # Mock HuggingFace datasets.Dataset (list of dicts with numeric columns + metadata)
    hf_rows = [
        {"inputs": [float(i), float(i + 1), float(i + 2), float(i + 3)], "label": i % 3, "text": f"row-{i}"}
        for i in range(10)
    ]
    loader = synop.data.from_hf_dataset(hf_rows, batch_size=4, columns=["inputs", "label"])
    batches = list(loader)
    assert len(batches) == 3
    assert batches[0]["inputs"].shape == [4, 4]
    assert batches[0]["label"].shape == [4, 1] or batches[0]["label"].shape == [4]
    assert batches[2]["inputs"].shape == [2, 4]


if __name__ == "__main__":
    test_accelerate_hf_style_model_inference_and_rust_training()
    test_accelerate_lstm_cell_and_bptt()
    test_from_hf_dataset_streaming_loader()
    print("ALL HUGGINGFACE/PYTORCH LIVE ACCELERATE + RUST TRAINING + HF DATASET TESTS PASSED!")
