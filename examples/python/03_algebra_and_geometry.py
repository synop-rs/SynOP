"""SynOP Math Tutorial Example 03: Layer 1 Algebra & Layer 2 Tensor Geometry.

Demonstrates:
  1. PrimeField (F_p) & ModRing (Z/mZ) exact arithmetic
  2. SO3 / SE3 Lie group exp_map, log_map, and AlgebraEngine folding
  3. AlgebraEngine.verify_composition (MorphismSpec) & fold_sequential_linears
  4. AlgebraEngine.check_so3_equivariance
  5. Layer 2 Tensor Geometry: MetricTensor, wedge_product, Christoffel symbols,
     and Ricci / Scalar curvature on the 2-sphere S^2(r) (exact R = 2 / r^2).
"""

from __future__ import annotations

import math

import synop
from synop import algebra, geometry, nn


def main() -> None:
    print("=== 1. 유한체(PrimeField)와 잉여환(ModRing) ===")
    fp = algebra.PrimeField(17)
    inv5 = fp.inv(5)
    print(f"F_17: 5^-1 = {inv5}, 5 * 5^-1 mod 17 = {fp.mul(5, inv5)}")
    print(f"F_17: (12 + 9) mod 17 = {fp.add(12, 9)}, 3^16 mod 17 = {fp.pow(3, 16)}")

    ring = algebra.ModRing(12)
    print(f"Z/12Z: (7 + 8) mod 12 = {ring.add(7, 8)}, (5 * 5) mod 12 = {ring.mul(5, 5)}")

    print("\n=== 2. 3D 리 군(SO3 · SE3)과 AlgebraEngine 접기 ===")
    r1 = algebra.SO3.exp_map([0.0, 0.0, math.pi / 4.0])
    r2 = algebra.SO3.exp_map([0.0, 0.0, math.pi / 4.0])
    r_folded = algebra.AlgebraEngine.fold_so3_chain([r1, r2])
    v = [1.0, 0.0, 0.0]
    v_seq = r2.act(r1.act(v))
    v_fold = r_folded.act(v)
    print(f"SO3 90deg 순차 회전={ [round(x, 6) for x in v_seq] }, 접기 회전={ [round(x, 6) for x in v_fold] }")
    print(f"SO3 log_map(folded) = { [round(x, 6) for x in r_folded.log_map()] } (기대 z=pi/2={math.pi/2:.6f})")

    t1 = algebra.SE3(r1, [1.0, 0.0, 0.0])
    t2 = algebra.SE3(r2, [0.0, 2.0, 0.0])
    t_folded = algebra.AlgebraEngine.fold_se3_chain([t1, t2])
    p_seq = t2.act(t1.act([1.0, 0.0, 0.0]))
    p_fold = t_folded.act([1.0, 0.0, 0.0])
    print(f"SE3 순차 변환={ [round(x, 6) for x in p_seq] }, 접기 변환={ [round(x, 6) for x in p_fold] }")

    print("\n=== 3. 사상 합성 검증(MorphismSpec) · Linear 접기 · SO3 등변성 ===")
    free = geometry.SpaceSpec.free()
    simplex = geometry.SpaceSpec.intrinsic(geometry.Manifold.simplex())
    sphere = geometry.SpaceSpec.intrinsic(geometry.Manifold.sphere())
    m_ok = algebra.AlgebraEngine.verify_composition([
        algebra.MorphismSpec("softmax", free, simplex),
        algebra.MorphismSpec("kl_head", simplex, free),
    ])
    m_bad = algebra.AlgebraEngine.verify_composition([
        algebra.MorphismSpec("softmax", free, simplex),
        algebra.MorphismSpec("spherical_attn", sphere, free),
    ])
    print(f"MorphismSpec 합성 검증(정합): {m_ok}")
    print(f"MorphismSpec 합성 검증(충돌): {m_bad}")

    seq = nn.Sequential(
        nn.Linear(4, 6, bias=True, seed=7),
        nn.Linear(6, 3, bias=True, seed=13),
    )
    folded_seq = algebra.AlgebraEngine.fold_sequential_linears(seq)
    x_in = synop.Tensor.from_list([0.2, -0.4, 0.7, 0.1], [1, 4])
    y_orig = seq(x_in).tolist()
    y_fold = folded_seq(x_in).tolist()
    max_diff = max(abs(a - b) for a, b in zip(y_orig, y_fold))
    print(f"Sequential Linear 접기: {len(seq)}층 -> {len(folded_seq)}층, max_diff={max_diff:.3e}")

    # 등변 함수 f(v) = 2.5 * v (스칼라 배수는 모든 SO(3) 회전에 등변)
    eq_good = algebra.AlgebraEngine.check_so3_equivariance(
        lambda u: [2.5 * c for c in u],
        [1.0, -0.5, 0.8],
        [[0.3, -0.2, 0.5], [-0.4, 0.7, 0.1]],
    )
    # 비등변 함수 f(v) = [v0 + 1, v1, v2] (고정 축 편향)
    eq_bad = algebra.AlgebraEngine.check_so3_equivariance(
        lambda u: [u[0] + 1.0, u[1], u[2]],
        [1.0, -0.5, 0.8],
        [[0.3, -0.2, 0.5], [-0.4, 0.7, 0.1]],
    )
    print(f"SO3 등변성(2.5*v): {eq_good}")
    print(f"SO3 등변성(고정편향): {eq_bad}")

    print("\n=== 4. 텐서 기하학: 외적(wedge), 크리스토펠 기호, 구면 S^2 곡률 ===")
    w = geometry.wedge_product([1.0, 2.0, 0.0], [0.0, 1.0, 3.0])
    print(f"wedge([1,2,0], [0,1,3]) = {list(w)}")

    radius = 2.0

    def sphere_metric(coords: list[float]) -> geometry.MetricTensor:
        theta = coords[0]
        r2 = radius * radius
        s2 = math.sin(theta) ** 2
        return geometry.MetricTensor(2, [r2, 0.0, 0.0, r2 * s2])

    pt = [math.pi / 3.0, 0.4]
    gamma = geometry.christoffel_symbols(sphere_metric, pt)
    # 2-구면에서 Gamma^theta_{phi,phi} = -sin(theta)cos(theta), Gamma^phi_{theta,phi} = cot(theta)
    g_theta_phiphi = gamma[0 * 4 + 1 * 2 + 1]
    g_phi_thetaphi = gamma[1 * 4 + 0 * 2 + 1]
    expected_g1 = -math.sin(pt[0]) * math.cos(pt[0])
    expected_g2 = math.cos(pt[0]) / math.sin(pt[0])
    print(
        f"S^2(r={radius}) Christoffel: "
        f"Gamma^theta_phiphi={g_theta_phiphi:.6f} (exact={expected_g1:.6f}), "
        f"Gamma^phi_thetaphi={g_phi_thetaphi:.6f} (exact={expected_g2:.6f})"
    )

    ricci, scalar_r = geometry.ricci_and_scalar_curvature(sphere_metric, pt)
    exact_scalar_r = 2.0 / (radius * radius)
    print(
        f"S^2(r={radius}) Scalar curvature R={scalar_r:.6f} "
        f"(exact 2/r^2={exact_scalar_r:.6f}, err={abs(scalar_r - exact_scalar_r):.2e})"
    )
    print(f"Ricci R_ij = {[round(v, 6) for v in ricci]}")


if __name__ == "__main__":
    main()
