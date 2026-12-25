"""SynOP Layer 2 Tensor Geometry (`MetricTensor`, `Manifold`, `SpaceSpec`, `wedge_product`,
`christoffel_symbols`, `ricci_and_scalar_curvature`)."""

from __future__ import annotations

from typing import Callable

from synop._core import autograd as _ag

MetricTensor = _ag.MetricTensor
Manifold = _ag.Manifold
SpaceSpec = _ag.SpaceSpec
wedge_product = _ag.py_wedge_product


def christoffel_symbols(
    metric_fn: Callable[[list[float]], MetricTensor],
    x: list[float],
    *,
    h: float = 1e-5,
) -> list[float]:
    """Levi-Civita Christoffel symbols `Γ^k_{ij}(x)` as flat `d*d*d` array."""
    d = len(x)
    m0 = metric_fn(list(x))
    dg = [0.0] * (d * d * d)
    pt = list(x)
    inv_2h = 0.5 / h
    for l in range(d):
        orig = pt[l]
        pt[l] = orig + h
        mp = metric_fn(list(pt)).components
        pt[l] = orig - h
        mm = metric_fn(list(pt)).components
        pt[l] = orig
        for idx in range(d * d):
            dg[l * d * d + idx] = (mp[idx] - mm[idx]) * inv_2h

    g_inv = m0.inverse_components
    gamma = [0.0] * (d * d * d)
    for k in range(d):
        for i in range(d):
            for j in range(d):
                s = 0.0
                for l in range(d):
                    term = (
                        dg[i * d * d + j * d + l]
                        + dg[j * d * d + i * d + l]
                        - dg[l * d * d + i * d + j]
                    )
                    s += 0.5 * g_inv[k * d + l] * term
                gamma[k * d * d + i * d + j] = s
    return gamma


def ricci_and_scalar_curvature(
    metric_fn: Callable[[list[float]], MetricTensor],
    x: list[float],
    *,
    h: float = 1e-4,
) -> tuple[list[float], float]:
    """Ricci curvature tensor `R_{ij}` (flat `d*d`) and scalar curvature `R = g^{ij} R_{ij}`."""
    d = len(x)
    m0 = metric_fn(list(x))
    g0 = christoffel_symbols(metric_fn, x, h=h)
    dgamma = [[0.0] * (d * d * d) for _ in range(d)]
    pt = list(x)
    inv_2h = 0.5 / h
    for a in range(d):
        orig = pt[a]
        pt[a] = orig + h
        gp = christoffel_symbols(metric_fn, pt, h=h)
        pt[a] = orig - h
        gm = christoffel_symbols(metric_fn, pt, h=h)
        pt[a] = orig
        for idx in range(d * d * d):
            dgamma[a][idx] = (gp[idx] - gm[idx]) * inv_2h

    def g_idx(k: int, i: int, j: int) -> int:
        return k * d * d + i * d + j

    ricci = [0.0] * (d * d)
    for i in range(d):
        for j in range(d):
            r_ij = 0.0
            for k in range(d):
                r_ij += dgamma[k][g_idx(k, i, j)] - dgamma[j][g_idx(k, i, k)]
                for l in range(d):
                    r_ij += (
                        g0[g_idx(k, k, l)] * g0[g_idx(l, i, j)]
                        - g0[g_idx(k, j, l)] * g0[g_idx(l, i, k)]
                    )
            ricci[i * d + j] = r_ij

    g_inv = m0.inverse_components
    scalar = sum(g_inv[i * d + j] * ricci[i * d + j] for i in range(d) for j in range(d))
    return ricci, scalar


__all__ = [
    "MetricTensor",
    "Manifold",
    "SpaceSpec",
    "wedge_product",
    "christoffel_symbols",
    "ricci_and_scalar_curvature",
]
