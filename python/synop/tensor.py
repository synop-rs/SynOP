"""Layer 2 (`synop-tensor`) — Einsum, exact/iterative/randomized linalg, sparse CSR & spatial ops."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

from synop._core import Tensor
from synop._core import tensor as _tensor


class TensorType(str, Enum):
    """Unified representation type within the SynOP `Tensor` family."""

    DENSE = "dense"
    SPARSE_CSR = "sparse_csr"
    SPARSE_COO = "sparse_coo"
    SPARSE_CSC = "sparse_csc"
    SPARSE_BSR = "sparse_bsr"
    META = "meta"

    @property
    def is_dense(self) -> bool:
        return self is TensorType.DENSE

    @property
    def is_sparse(self) -> bool:
        return self in (
            TensorType.SPARSE_CSR,
            TensorType.SPARSE_COO,
            TensorType.SPARSE_CSC,
            TensorType.SPARSE_BSR,
        )

    @property
    def is_meta(self) -> bool:
        return self is TensorType.META


@dataclass(frozen=True)
class MetaTensor:
    """Zero-storage metadata tensor describing shape, contiguous strides, and dtype."""

    shape: tuple[int, ...]
    dtype: str = "float32"

    @classmethod
    def from_tensor(cls, t: Tensor) -> "MetaTensor":
        return cls(shape=tuple(int(d) for d in t.shape), dtype=str(t.dtype))

    @property
    def tensor_type(self) -> TensorType:
        return TensorType.META

    @property
    def rank(self) -> int:
        return len(self.shape)

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def strides(self) -> tuple[int, ...]:
        acc = 1
        out: list[int] = [0] * len(self.shape)
        for i in range(len(self.shape) - 1, -1, -1):
            out[i] = acc
            acc *= max(1, self.shape[i])
        return tuple(out)


def tensor_type(obj: Any) -> TensorType:
    """Classifies any SynOP tensor object (`Tensor`, sparse matrix, or `MetaTensor`)."""
    if isinstance(obj, MetaTensor):
        return TensorType.META
    if isinstance(obj, Tensor):
        return TensorType.DENSE
    if isinstance(obj, CsrMatrix):
        return TensorType.SPARSE_CSR
    if isinstance(obj, CooMatrix):
        return TensorType.SPARSE_COO
    if isinstance(obj, CscMatrix):
        return TensorType.SPARSE_CSC
    if isinstance(obj, BsrMatrix):
        return TensorType.SPARSE_BSR
    raise TypeError(f"Unsupported tensor object: {type(obj).__name__}")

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
    "TensorType",
    "MetaTensor",
    "tensor_type",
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
