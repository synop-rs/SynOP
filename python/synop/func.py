"""PyTorch-compatible `synop.func` functional transforms (`vmap`, `jacrev`, `jacfwd`, `hessian`, `vjp`)."""

from synop.ops.sparse_func import hessian, jacfwd, jacrev, vjp, vmap

__all__ = ["vmap", "jacrev", "jacfwd", "hessian", "vjp"]
