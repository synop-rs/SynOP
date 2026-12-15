"""Layer 2 (`synop-tensor`) — Einsum, exact/iterative/randomized linalg, sparse CSR & spatial ops."""

from __future__ import annotations

from synop._core import Tensor
from synop._core import tensor as _t

CsrMatrix = _t.CsrMatrix
CooMatrix = _t.CooMatrix
CscMatrix = _t.CscMatrix
BsrMatrix = _t.BsrMatrix
EinsumSpec = _t.EinsumSpec
contiguous_shape_strides = _t.contiguous_shape_strides
tensor_meta = _t.tensor_meta
linalg_telemetry_counters = _t.linalg_telemetry_counters
einsum = _t.einsum
scaled_mm = _t.scaled_mm
grouped_mm = _t.grouped_mm
cholesky = _t.cholesky
lu = _t.lu
qr = _t.qr
eigh = _t.eigh
svd = _t.svd
solve = _t.solve
triangular_solve = _t.triangular_solve
inv = _t.inv
pinv = _t.pinv
det = _t.det
slogdet = _t.slogdet
matrix_norm = _t.matrix_norm
nuclear_norm = _t.nuclear_norm
cond = _t.cond
matrix_exp = _t.matrix_exp
matrix_sqrt_spd = _t.matrix_sqrt_spd
newton_schulz_orthogonalize = _t.newton_schulz_orthogonalize
solve_cg = _t.solve_cg
solve_gmres = _t.solve_gmres
randomized_svd = _t.randomized_svd
hutchinson_trace = _t.hutchinson_trace
knn_search = _t.knn_search
radius_search = _t.radius_search
ball_query = _t.ball_query
farthest_point_sampling = _t.farthest_point_sampling
scatter_reduce = _t.scatter_reduce
scatter_softmax = _t.scatter_softmax

__all__ = [
    "Tensor",
    "CsrMatrix",
    "CooMatrix",
    "CscMatrix",
    "BsrMatrix",
    "EinsumSpec",
    "contiguous_shape_strides",
    "tensor_meta",
    "linalg_telemetry_counters",
    "einsum",
    "scaled_mm",
    "grouped_mm",
    "cholesky",
    "lu",
    "qr",
    "eigh",
    "svd",
    "solve",
    "triangular_solve",
    "inv",
    "pinv",
    "det",
    "slogdet",
    "matrix_norm",
    "nuclear_norm",
    "cond",
    "matrix_exp",
    "matrix_sqrt_spd",
    "newton_schulz_orthogonalize",
    "solve_cg",
    "solve_gmres",
    "randomized_svd",
    "hutchinson_trace",
    "knn_search",
    "radius_search",
    "ball_query",
    "farthest_point_sampling",
    "scatter_reduce",
    "scatter_softmax",
]
