"""Layer 2 (`synop-tensor`) — Einsum, exact/iterative/randomized linalg, sparse CSR & spatial ops."""

from __future__ import annotations

from synop._core import Tensor
from synop._core import tensor as _tensor

CsrMatrix = _tensor.CsrMatrix
CooMatrix = _tensor.CooMatrix
CscMatrix = _tensor.CscMatrix
BsrMatrix = _tensor.BsrMatrix
EinsumSpec = _tensor.EinsumSpec
contiguous_shape_strides = _tensor.contiguous_shape_strides
tensor_meta = _tensor.tensor_meta
linalg_telemetry_counters = _tensor.linalg_telemetry_counters
einsum = _tensor.einsum
scaled_mm = _tensor.scaled_mm
grouped_mm = _tensor.grouped_mm
cholesky = _tensor.cholesky
lu = _tensor.lu
qr = _tensor.qr
eigh = _tensor.eigh
svd = _tensor.svd
solve = _tensor.solve
triangular_solve = _tensor.triangular_solve
inv = _tensor.inv
pinv = _tensor.pinv
det = _tensor.det
slogdet = _tensor.slogdet
matrix_norm = _tensor.matrix_norm
nuclear_norm = _tensor.nuclear_norm
cond = _tensor.cond
matrix_exp = _tensor.matrix_exp
matrix_sqrt_spd = _tensor.matrix_sqrt_spd
newton_schulz_orthogonalize = _tensor.newton_schulz_orthogonalize
solve_cg = _tensor.solve_cg
solve_gmres = _tensor.solve_gmres
randomized_svd = _tensor.randomized_svd
hutchinson_trace = _tensor.hutchinson_trace
knn_search = _tensor.knn_search
radius_search = _tensor.radius_search
ball_query = _tensor.ball_query
farthest_point_sampling = _tensor.farthest_point_sampling
scatter_reduce = _tensor.scatter_reduce
scatter_softmax = _tensor.scatter_softmax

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
