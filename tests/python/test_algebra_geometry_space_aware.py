"""End-to-end tests for Algebra (GF(p), SO(3), SE(3)), Tensor Geometry (MetricTensor, Christoffel,
Ricci scalar R=2 on S^2, wedge), and Space-Aware mHC optimization (Birkhoff + Simplex + Box + Free).
"""

from __future__ import annotations

import math

import synop
from synop import algebra, geometry, nn, optim


def test_algebra_prime_field_mod_ring_so3_se3() -> None:
    gf = algebra.PrimeField(17)
    for a in range(1, 17):
        assert gf.mul(a, gf.inv(a)) == 1
        assert gf.pow(a, 16) == 1

    z12 = algebra.ModRing(12)
    assert z12.try_inv(5) == 5
    assert z12.try_inv(6) is None

    omega = [0.3, -0.5, 0.7]
    rot = algebra.SO3.exp_map(omega)
    assert rot.is_valid(1e-12)
    back = rot.log_map()
    for a, b in zip(omega, back):
        assert abs(a - b) < 1e-10

    g = algebra.SE3(rot, [1.0, -2.0, 3.0])
    p = [0.5, 1.5, -0.5]
    p_back = g.inverse().act(g.act(p))
    for a, b in zip(p, p_back):
        assert abs(a - b) < 1e-12


def test_geometry_metric_christoffel_ricci_on_unit_sphere_and_wedge() -> None:
    def sphere_metric(pt: list[float]) -> geometry.MetricTensor:
        s = math.sin(pt[0])
        return geometry.MetricTensor(2, [1.0, 0.0, 0.0, s * s])

    theta = 1.0
    m = sphere_metric([theta, 0.5])
    v = [2.0, 3.0]
    v_back = m.raise_index(m.lower_index(v))
    assert abs(v[0] - v_back[0]) < 1e-12 and abs(v[1] - v_back[1]) < 1e-12

    gamma = geometry.christoffel_symbols(sphere_metric, [theta, 0.5], h=1e-5)
    assert abs(gamma[0 * 4 + 1 * 2 + 1] - (-math.sin(theta) * math.cos(theta))) < 1e-7

    _ricci, scalar = geometry.ricci_and_scalar_curvature(sphere_metric, [theta, 0.5], h=1e-4)
    assert abs(scalar - 2.0) < 1e-4

    w = geometry.wedge_product([1.0, 2.0, 3.0], [4.0, 5.0, 6.0])
    for i in range(3):
        assert w[i * 3 + i] == 0.0
        for j in range(3):
            assert abs(w[i * 3 + j] + w[j * 3 + i]) < 1e-12


def test_space_aware_mhc_optimizer_preserves_birkhoff_simplex_box() -> None:
    # Simulate the 4 parameter spaces inside a ManifoldHyperConnection layer:
    # 1) H_res ∈ Birkhoff(2) (Intrinsic)
    # 2) alpha_pre ∈ Simplex(2) (Intrinsic)
    # 3) beta_post ∈ Box([0,0], [1,1]) (Projected)
    # 4) W ∈ Euclidean (Free)
    h_space = synop.SpaceSpec.intrinsic(synop.Manifold.birkhoff(2, sinkhorn_iters=25))
    a_space = synop.SpaceSpec.intrinsic(synop.Manifold.simplex())
    b_space = synop.SpaceSpec.projected(synop.Domain.box_domain([0.0, 0.0], [1.0, 1.0]))
    w_space = synop.SpaceSpec.free()

    h_param = nn.Parameter(synop.Tensor.from_list([0.6, 0.4, 0.4, 0.6], [2, 2]), space=h_space)
    a_param = nn.Parameter(synop.Tensor.from_list([0.5, 0.5], [2]), space=a_space)
    b_param = nn.Parameter(synop.Tensor.from_list([0.5, 0.5], [2]), space=b_space)
    w_param = nn.Parameter(synop.Tensor.from_list([1.0, -1.0], [2]), space=w_space)

    optimizer = optim.AdamW([h_param, a_param, b_param, w_param], lr=0.2, weight_decay=0.0)

    with synop.analysis_engine(clip_max_norm=10.0, non_finite="reject"):
        for _ in range(5):
            # Supply synthetic finite gradients directly to test Space-Aware Step
            h_param.grad = synop.Tensor.from_list([2.0, -3.0, -1.5, 2.5], [2, 2])
            a_param.grad = synop.Tensor.from_list([1.5, -1.5], [2])
            b_param.grad = synop.Tensor.from_list([-10.0, 10.0], [2])
            w_param.grad = synop.Tensor.from_list([0.5, -0.5], [2])
            res = optimizer.step()
            assert res["status"] == "applied"

            assert h_space.contains(h_param.data.tolist(), tol=1e-6), f"H_res left B_2: {h_param.data.tolist()}"
            assert a_space.contains(a_param.data.tolist(), tol=1e-6), f"alpha left Simplex: {a_param.data.tolist()}"
            assert b_space.contains(b_param.data.tolist(), tol=1e-6), f"beta left Box: {b_param.data.tolist()}"
            assert w_space.contains(w_param.data.tolist(), tol=1e-6)
