"""Tests for `TensorType` / `TensorDescriptor` SPI, `compute -> nn.functional -> nn.Module`,
and `AnalysisEngine` (differentiation + integration + Module-level engine control).
"""

from __future__ import annotations

import math

import synop
from synop import compute, nn, optim, tensor


def test_tensor_type_and_custom_tensor_descriptor() -> None:
    x = synop.Tensor.from_list([1.0, 0.0, 0.0, 2.0], [2, 2])
    assert synop.tensor_type(x) == synop.TensorType.DENSE
    assert synop.tensor_type(x).is_dense

    csr = tensor.CsrMatrix.from_dense(x, 1e-6)
    assert synop.tensor_type(csr) == synop.TensorType.SPARSE_CSR
    assert synop.tensor_type(csr).is_sparse

    class CustomRaggedTensor:
        @property
        def tensor_type(self) -> synop.TensorType:
            return synop.TensorType.CUSTOM

        def tensor_meta(self) -> dict[str, object]:
            return {"shape": [4, 8], "dtype": "float32", "numel": 32}

    custom = CustomRaggedTensor()
    assert synop.tensor_type(custom) == synop.TensorType.CUSTOM
    assert synop.tensor_type(custom).is_custom


def test_functional_inherits_atomic_compute_and_tracks_in_analysis_engine() -> None:
    x = synop.Tensor.from_list([-2.0, -0.5, 0.0, 1.5, 3.0, -1.0], [2, 3])
    y_compute = compute.activation(x, "relu")
    with synop.no_grad():
        y_func = nn.functional.relu(x)
        assert isinstance(y_func, synop.Tensor)
        assert y_func.tolist() == y_compute.tolist()

    fc = nn.Linear(3, 2, seed=7)
    target = synop.Tensor.from_list([1.0, 0.0, 0.0, 1.0], [2, 2])
    with synop.analysis_engine():
        out = nn.functional.relu(fc(x))
        loss = nn.functional.mse_loss(out, target)
        res = loss.backward()
        assert res["status"] == "ready"
        assert fc.weight_param.grad is not None


def test_module_controls_analysis_engine_for_train_and_integration() -> None:
    eng = synop.AnalysisEngineSession(synop.GradPolicy(clip_max_norm=5.0, non_finite="reject"))
    model = nn.Sequential(nn.Linear(4, 8, seed=7), nn.ReLU(), nn.Linear(8, 3, seed=13))
    model.bind_engine(eng)
    optimizer = optim.AdamW(model.parameters(), lr=0.05, weight_decay=0.0)

    x = synop.Tensor.from_list(
        [0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9], [2, 4]
    )
    y = synop.Tensor.from_u32_list([0, 2], [2])

    loss1, out1 = model.train_step(optimizer, x, y)
    loss2, out2 = model.train_step(optimizer, x, y)
    assert out1["status"] == "applied"
    assert out2["status"] == "applied"
    assert loss2 < loss1
    assert eng.step_count == 2

    # Numerical integration & RK4 ODE on the same CalculusEngine
    area = eng.integrate_1d(math.sin, 0.0, math.pi, n_panels=8, rule="gauss_legendre4")
    assert abs(area - 2.0) < 1e-10

    y0 = synop.Tensor.from_list([1.0, 2.0], [2])
    y1 = eng.ode_solve_rk4(
        lambda _t, state: synop.Tensor.from_list([-v for v in state.tolist()], [2]),
        y0,
        0.0,
        1.0,
        steps=20,
    ).tolist()
    e_inv = math.exp(-1.0)
    assert abs(y1[0] - e_inv) < 1e-5
    assert abs(y1[1] - 2.0 * e_inv) < 1e-5

    # Integrate module output over t in [0, 1]
    integrated = model.integrate_output(
        lambda t: synop.Tensor.from_list([t, 1.0 - t, 0.5, 0.25], [1, 4]),
        0.0,
        1.0,
        n_panels=4,
        rule="simpson",
    )
    assert list(integrated.shape) == [1, 3]
