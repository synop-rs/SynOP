"""GPU-native & CPU Sparse Tensor Operations (`synop.sparse`).

Provides warp-cooperative CUDA CSR SpMM, COO SpMM, and high-level sparse matrix types
(`CsrMatrix`, `CooMatrix`, `BsrMatrix`).
"""

from __future__ import annotations

from synop._core import sparse as _sparse, tensor as _tensor

coo_spmm = _sparse.coo_spmm
csr_spmm = _sparse.csr_spmm
BsrMatrix = _tensor.BsrMatrix
CooMatrix = _tensor.CooMatrix
CsrMatrix = _tensor.CsrMatrix

__all__ = [
    "csr_spmm",
    "coo_spmm",
    "CsrMatrix",
    "CooMatrix",
    "BsrMatrix",
]
