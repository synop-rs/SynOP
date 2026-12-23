"""End-to-end tests for Rust-backed `Domain`, `Manifold`, and `AnalysisEngine` operators."""

from __future__ import annotations

import math

import synop
from synop import analysis


def test_domains_simplex_ball_box_and_sampling() -> None:
    simplex = synop.Domain.simplex(3)
    proj = simplex.project([2.0, 1.0, -1.0])
    assert simplex.contains(proj, tol=1e-9)
    assert abs(sum(proj) - 1.0) < 1e-9

    ball = synop.Domain.ball([0.0, 0.0], 2.0)
    assert abs(ball.measure() - 4.0 * math.pi) < 1e-10
    bp = ball.project([3.0, 4.0])
    assert abs(bp[0] - 1.2) < 1e-10 and abs(bp[1] - 1.6) < 1e-10

    samples = simplex.sample_uniform(8, seed=42)
    assert len(samples) == 8
    assert all(simplex.contains(s, tol=1e-9) for s in samples)


def test_manifolds_sphere_and_birkhoff_riemannian_step() -> None:
    sphere = synop.Manifold.sphere()
    x = sphere.project([3.0, 4.0])
    nxt = sphere.riemannian_step(x, [0.5, -0.2], 0.1)
    assert abs(analysis.vector_norm(nxt, "l2") - 1.0) < 1e-12
    assert abs(sphere.geodesic_dist([1.0, 0.0], [0.0, 1.0]) - math.pi / 2.0) < 1e-12

    birk = synop.Manifold.birkhoff(2, sinkhorn_iters=25)
    b = birk.project([2.0, 1.0, 1.0, 3.0])
    assert abs((b[0] + b[1]) - 1.0) < 1e-8
    assert abs((b[0] + b[2]) - 1.0) < 1e-8


def test_analysis_engine_mc_integral_laplacian_divergence_solvers() -> None:
    with synop.analysis_engine() as eng:
        box2 = synop.Domain.box_domain([0.0, 0.0], [1.0, 1.0])
        mc = eng.monte_carlo_integrate(box2, lambda p: p[0] + p[1], n_samples=4096, seed=7)
        assert abs(mc - 1.0) < 0.03

        lap = eng.laplacian(lambda p: p[0] ** 2 + 3.0 * p[1] ** 2, [1.0, -2.0])
        assert abs(lap - 8.0) < 1e-5

        div = eng.divergence(lambda p: [2.0 * p[0], 5.0 * p[1]], [1.0, 2.0])
        assert abs(div - 7.0) < 1e-6

        fp, _ = eng.fixed_point(lambda p: [math.cos(p[0])], [0.5])
        assert abs(fp[0] - 0.7390851332) < 1e-8

        root, _ = eng.newton_1d(lambda x: x * x - 2.0, lambda x: 2.0 * x, 1.5)
        assert abs(root - math.sqrt(2.0)) < 1e-11
