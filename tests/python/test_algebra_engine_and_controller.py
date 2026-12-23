"""End-to-end tests for `AlgebraEngine` (composition, Lie/affine folding, equivariance)
and `TensorController` (real-time audit, drift repair, controlled_step).
"""

from __future__ import annotations

import synop
from synop import AlgebraEngine, MorphismSpec, TensorController, algebra, nn, optim


def test_algebra_engine_composition_lie_fold_and_equivariance() -> None:
    simplex = synop.SpaceSpec.intrinsic(synop.Manifold.simplex())
    sphere = synop.SpaceSpec.intrinsic(synop.Manifold.sphere())

    ok = AlgebraEngine.verify_composition([
        MorphismSpec("softmax", synop.SpaceSpec.free(), simplex),
        MorphismSpec("kl_head", simplex, synop.SpaceSpec.free()),
    ])
    assert ok["valid"] is True

    bad = AlgebraEngine.verify_composition([
        MorphismSpec("softmax", synop.SpaceSpec.free(), simplex),
        MorphismSpec("spherical_attn", sphere, synop.SpaceSpec.free()),
    ])
    assert bad["valid"] is False
    assert bad["mismatch_index"] == 0

    r1 = algebra.SO3.exp_map([0.2, 0.0, 0.0])
    r2 = algebra.SO3.exp_map([0.0, -0.4, 0.3])
    folded = AlgebraEngine.fold_so3_chain([r1, r2])
    v = [1.0, 2.0, -1.5]
    a = list(r2.act(list(r1.act(v))))
    b = list(folded.act(v))
    for x, y in zip(a, b):
        assert abs(x - y) < 1e-12

    eq = AlgebraEngine.check_so3_equivariance(
        lambda p: [2.5 * p[0], 2.5 * p[1], 2.5 * p[2]],
        v,
        [[0.4, -0.2, 0.1], [-0.3, 0.6, -0.5]],
    )
    assert eq["is_equivariant"] is True

    non_eq = AlgebraEngine.check_so3_equivariance(
        lambda p: [p[0], 0.0, 0.0],
        v,
        [[0.0, 0.0, 1.0]],
    )
    assert non_eq["is_equivariant"] is False


def test_algebra_engine_folds_consecutive_linears_exactly() -> None:
    seq = nn.Sequential(
        nn.Linear(4, 6, bias=True, seed=7),
        nn.Linear(6, 3, bias=True, seed=13),
        nn.ReLU(),
        nn.Linear(3, 2, bias=True, seed=19),
    )
    folded = AlgebraEngine.fold_sequential_linears(seq)
    assert len(folded) == 3  # Linear(4->3), ReLU, Linear(3->2)

    x = synop.Tensor.from_list([0.5, -0.3, 0.8, 0.2, -0.4, 0.1, 0.6, -0.7], [2, 4])
    with synop.no_grad():
        y_orig = seq(x).tolist()
        y_fold = folded(x).tolist()
    for a, b in zip(y_orig, y_fold):
        assert abs(a - b) < 1e-5


def test_tensor_controller_detects_repairs_drift_and_runs_controlled_step() -> None:
    class SphericalHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(4, 3, bias=True, seed=7)
            self.scale = nn.Parameter(
                synop.Tensor.from_list([3.0, 4.0], [2]),  # Intentionally off unit sphere!
                space=synop.SpaceSpec.intrinsic(synop.Manifold.sphere()),
            )

        def forward(self, x):
            return self.fc(x)

    eng = synop.AnalysisEngineSession(synop.GradPolicy(clip_max_norm=5.0, non_finite="reject"))
    model = SphericalHead().bind_engine(eng)
    ctrl = TensorController(model)

    pre = ctrl.audit()
    assert pre["healthy"] is False
    assert "scale" in pre["drift_params"]

    repaired = ctrl.enforce_spaces()
    assert repaired == ["scale"]
    assert ctrl.audit()["healthy"] is True

    optimizer = optim.AdamW(model.fc.parameters(), lr=0.05, weight_decay=0.0)
    x = synop.Tensor.from_list([0.5, -0.2, 0.8, 0.1, -0.3, 0.7, 0.2, 0.9], [2, 4])
    y = synop.Tensor.from_u32_list([0, 2], [2])

    res = ctrl.controlled_step(optimizer, x, y)
    assert res["step"]["status"] == "applied"
    assert res["post_audit"]["healthy"] is True
