"""SynOP Mathematical Analysis module (`Domain`, `Manifold`, `AnalysisEngine`, norms, operators)."""

from __future__ import annotations

from synop._core import autograd as _ag
from synop.engine import (
    AnalysisEngineSession,
    GradPolicy,
    ParamId,
    analysis_engine,
    no_grad,
    quadrature_nodes_weights,
)

Domain = _ag.Domain
Manifold = _ag.Manifold
SpaceSpec = _ag.SpaceSpec
vector_norm = _ag.py_vector_norm
vector_distance = _ag.py_vector_distance

__all__ = [
    "Domain",
    "Manifold",
    "SpaceSpec",
    "vector_norm",
    "vector_distance",
    "AnalysisEngineSession",
    "GradPolicy",
    "ParamId",
    "analysis_engine",
    "no_grad",
    "quadrature_nodes_weights",
]
