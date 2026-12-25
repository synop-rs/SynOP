"""Linear Algebra (`synop.linalg`) — CPU & CUDA cuSOLVER decompositions and solvers.

PyTorch-compatible top-level namespace wrapping SynOP's exact decompositions,
Krylov iterative solvers, and randomized spectral primitives.
"""

from __future__ import annotations

from synop._core import tensor as _tensor

cholesky = _tensor.cholesky
cond = _tensor.cond
det = _tensor.det
eigh = _tensor.eigh
hutchinson_trace = _tensor.hutchinson_trace
inv = _tensor.inv
lu = _tensor.lu
matrix_exp = _tensor.matrix_exp
matrix_norm = _tensor.matrix_norm
matrix_sqrt_spd = _tensor.matrix_sqrt_spd
newton_schulz_orthogonalize = _tensor.newton_schulz_orthogonalize
nuclear_norm = _tensor.nuclear_norm
pinv = _tensor.pinv
qr = _tensor.qr
randomized_svd = _tensor.randomized_svd
slogdet = _tensor.slogdet
solve = _tensor.solve
solve_cg = _tensor.solve_cg
solve_gmres = _tensor.solve_gmres
svd = _tensor.svd
triangular_solve = _tensor.triangular_solve

__all__ = [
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
]
