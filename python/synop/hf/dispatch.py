"""Universal `TorchFunctionMode` reinterpreter controller (`synop.hf.dispatch`)."""

from __future__ import annotations

from typing import Any, Callable, Dict, Optional

from synop.hf.autograd_math import make_autograd_ops
from synop.hf.bridge import ReinterpretationStats, _any_requires_grad, _is_floating_pt
from synop.hf.dispatch_extended import handle_extended_op
from synop.hf.dispatch_math import handle_math_op
from synop.hf.dispatch_nn import handle_nn_op

_NOT_HANDLED = object()

_METADATA_OP_NAMES = frozenset({
    "__get__", "__set__", "shape", "size", "dim", "ndim", "numel", "dtype", "device",
    "is_floating_point", "is_complex", "is_contiguous", "is_cuda", "is_meta", "requires_grad",
    "grad", "grad_fn", "layout", "stride", "storage_offset", "element_size", "data",
    "view", "reshape", "transpose", "permute", "contiguous", "expand", "expand_as",
    "unsqueeze", "squeeze", "flatten", "unflatten", "movedim", "moveaxis", "swapaxes", "swapdims",
    "narrow", "slice", "select", "chunk", "split", "tensor_split", "unbind", "getitem", "__getitem__",
    "__setitem__", "index_select", "gather", "scatter", "scatter_", "masked_fill", "masked_fill_",
    "to", "type", "type_as", "float", "half", "bfloat16", "double", "int", "long", "bool", "cpu", "cuda",
    "clone", "detach", "copy_", "fill_", "zero_", "new_empty", "new_zeros", "new_ones", "new_full",
    "new_tensor", "empty", "empty_like", "zeros", "zeros_like", "ones", "ones_like", "full", "full_like",
    "arange", "linspace", "eye", "triu", "tril", "tensor", "as_tensor", "from_dlpack", "__dlpack__",
    "cat", "concat", "concatenate", "stack", "hstack", "vstack", "repeat", "repeat_interleave", "tile",
    "broadcast_to", "broadcast_tensors", "where", "nonzero", "argmax", "argmin", "topk", "sort", "argsort",
    "eq", "ne", "lt", "le", "gt", "ge", "__eq__", "__ne__", "__lt__", "__le__", "__gt__", "__ge__",
    "logical_and", "logical_or", "logical_not", "bitwise_and", "bitwise_or", "bitwise_not", "bitwise_xor",
    "__and__", "__or__", "__invert__", "__xor__", "any", "all", "isnan", "isinf", "isfinite",
    "item", "tolist", "equal", "allclose", "is_same_size", "t", "T", "mT", "flip", "roll", "diag",
    "tril_indices", "triu_indices", "meshgrid", "cumsum", "cumprod", "clamp_min", "clamp_max",
    "__len__", "__bool__", "__int__", "__float__", "__index__", "__format__", "__repr__", "__str__",
    "record_stream", "pin_memory", "share_memory_", "requires_grad_", "retain_grad",
    "register_hook", "_has_compatible_shallow_copy_type", "set_", "resize_", "as_strided", "data_ptr",
    "masked_scatter", "masked_scatter_", "view_as_complex", "view_as_real", "unfold",
    "index_copy", "index_copy_", "index_put", "index_put_", "index_fill", "index_fill_",
    "scatter_reduce", "scatter_reduce_", "take", "take_along_dim", "diagonal", "diag_embed",
    "tril_", "triu_", "conj", "conj_physical", "real", "imag", "resolve_conj", "resolve_neg",
    "bucketize", "searchsorted", "bincount", "unique", "unique_consecutive",
})


class _DispatchTables:
    """Prebuilt operator lookup tables cached once per process (zero per-call dict rebuilds)."""

    def __init__(self, torch: Any, F: Any) -> None:
        self.matmul_funcs = frozenset({
            torch.matmul, torch.mm, torch.bmm,
            torch.Tensor.__matmul__, torch.Tensor.matmul, torch.Tensor.bmm, torch.Tensor.mm,
        })
        self.grouped_mm_funcs = tuple(
            f for f in (getattr(torch, "_grouped_mm", None), getattr(F, "grouped_mm", None)) if f is not None
        )
        self.rms_norm_fn = getattr(F, "rms_norm", None)
        self.weight_norm_fn = getattr(torch, "_weight_norm", None)
        self.norm_funcs = frozenset(
            f for f in (
                torch.norm, torch.Tensor.norm,
                getattr(torch.linalg, "norm", None), getattr(torch.linalg, "vector_norm", None),
            ) if f is not None
        )
        self.softmax_funcs = frozenset({
            F.softmax, torch.softmax, torch.Tensor.softmax,
            F.log_softmax, torch.log_softmax, torch.Tensor.log_softmax,
        })
        self.log_softmax_funcs = frozenset({F.log_softmax, torch.log_softmax, torch.Tensor.log_softmax})
        self.scalar_loss_funcs = frozenset({F.mse_loss, F.l1_loss, F.smooth_l1_loss, F.binary_cross_entropy_with_logits})
        self.act_map = {
            F.relu: ("relu", 0.0), torch.relu: ("relu", 0.0), torch.Tensor.relu: ("relu", 0.0),
            F.silu: ("silu", 0.0),
            F.sigmoid: ("sigmoid", 0.0), torch.sigmoid: ("sigmoid", 0.0), torch.Tensor.sigmoid: ("sigmoid", 0.0),
            F.tanh: ("tanh", 0.0), torch.tanh: ("tanh", 0.0), torch.Tensor.tanh: ("tanh", 0.0),
            F.selu: ("selu", 0.0),
        }
        self.extra_act_funcs = frozenset({F.mish, F.hardswish, F.hardsigmoid, F.softplus, F.glu})
        self.unary_map = {
            torch.exp: "exp", torch.Tensor.exp: "exp",
            torch.log: "log", torch.Tensor.log: "log",
            torch.sqrt: "sqrt", torch.Tensor.sqrt: "sqrt",
            torch.rsqrt: "rsqrt", torch.Tensor.rsqrt: "rsqrt",
            torch.sin: "sin", torch.Tensor.sin: "sin",
            torch.cos: "cos", torch.Tensor.cos: "cos",
            torch.abs: "abs", torch.Tensor.abs: "abs",
            torch.neg: "neg", torch.Tensor.neg: "neg", torch.Tensor.__neg__: "neg",
        }
        self.pow_funcs = frozenset({torch.pow, torch.Tensor.pow, torch.Tensor.__pow__})
        self.square_funcs = frozenset({torch.square, torch.Tensor.square})
        self.clamp_funcs = frozenset({torch.clamp, torch.Tensor.clamp})
        self.log1p_expm1_funcs = frozenset({torch.log1p, torch.Tensor.log1p, torch.expm1, torch.Tensor.expm1})
        self.inplace_unary_act_map = {
            torch.Tensor.relu_: ("act", "relu"),
            torch.Tensor.tanh_: ("act", "tanh"),
            torch.Tensor.sigmoid_: ("act", "sigmoid"),
            torch.Tensor.abs_: ("unary", "abs"),
            torch.Tensor.neg_: ("unary", "neg"),
        }
        self.reciprocal_funcs = frozenset({torch.reciprocal, torch.Tensor.reciprocal})
        self.binary_map = {
            torch.add: "add", torch.Tensor.add: "add", torch.Tensor.__add__: "add", torch.Tensor.__radd__: "add",
            torch.sub: "sub", torch.Tensor.sub: "sub", torch.Tensor.__sub__: "sub",
            torch.mul: "mul", torch.Tensor.mul: "mul", torch.Tensor.__mul__: "mul", torch.Tensor.__rmul__: "mul",
            torch.div: "div", torch.true_divide: "div", torch.Tensor.div: "div", torch.Tensor.__truediv__: "div",
        }
        self.inplace_binary_map = {
            torch.Tensor.add_: "add", torch.Tensor.__iadd__: "add",
            torch.Tensor.sub_: "sub", torch.Tensor.__isub__: "sub",
            torch.Tensor.mul_: "mul", torch.Tensor.__imul__: "mul",
            torch.Tensor.div_: "div", torch.Tensor.__itruediv__: "div",
        }
        self.reduce_funcs = frozenset({torch.mean, torch.Tensor.mean, torch.sum, torch.Tensor.sum})
        self.var_std_funcs = frozenset({torch.var, torch.Tensor.var, torch.std, torch.Tensor.std})
        self.amax_amin_funcs = frozenset({torch.amax, torch.Tensor.amax, torch.amin, torch.Tensor.amin})
        self.index_add_funcs = frozenset({torch.index_add, torch.Tensor.index_add, torch.Tensor.index_add_})
        self.scatter_add_funcs = frozenset({torch.scatter_add, torch.Tensor.scatter_add, torch.Tensor.scatter_add_})
        vf = getattr(torch, "_VF", None)
        self.lstm_funcs = frozenset(f for f in (getattr(torch, "lstm", None), getattr(vf, "lstm", None)) if f is not None)
        self.gru_funcs = frozenset(f for f in (getattr(torch, "gru", None), getattr(vf, "gru", None)) if f is not None)
        self.elem_max_funcs = frozenset(f for f in (torch.maximum, torch.Tensor.maximum, getattr(torch, "fmax", None)) if f is not None)
        self.elem_minmax_funcs = self.elem_max_funcs | frozenset(
            f for f in (torch.minimum, torch.Tensor.minimum, getattr(torch, "fmin", None)) if f is not None
        )
        self.rounding_map = {
            torch.floor: ("floor", False), torch.Tensor.floor: ("floor", False), torch.Tensor.floor_: ("floor", True),
            torch.ceil: ("ceil", False), torch.Tensor.ceil: ("ceil", False), torch.Tensor.ceil_: ("ceil", True),
            torch.round: ("round", False), torch.Tensor.round: ("round", False), torch.Tensor.round_: ("round", True),
            torch.trunc: ("trunc", False), torch.Tensor.trunc: ("trunc", False), torch.Tensor.trunc_: ("trunc", True),
            torch.frac: ("frac", False), torch.Tensor.frac: ("frac", False),
            torch.sign: ("sign", False), torch.Tensor.sign: ("sign", False), torch.Tensor.sign_: ("sign", True),
        }
        self.special_unary_map = {
            torch.tan: "tan", torch.Tensor.tan: "tan",
            torch.sinh: "sinh", torch.Tensor.sinh: "sinh",
            torch.cosh: "cosh", torch.Tensor.cosh: "cosh",
            torch.erf: "erf", torch.Tensor.erf: "erf",
            torch.erfc: "erfc", torch.Tensor.erfc: "erfc",
            torch.log2: "log2", torch.Tensor.log2: "log2",
            torch.log10: "log10", torch.Tensor.log10: "log10",
            torch.exp2: "exp2", torch.Tensor.exp2: "exp2",
            F.logsigmoid: "logsigmoid",
        }
        sp_mod = getattr(torch, "special", None)
        if sp_mod is not None and hasattr(sp_mod, "erf"):
            self.special_unary_map[sp_mod.erf] = "erf"
        if sp_mod is not None and hasattr(sp_mod, "erfc"):
            self.special_unary_map[sp_mod.erfc] = "erfc"
        la = getattr(torch, "linalg", None)
        self.linalg_map = {}
        if la is not None:
            for nm in ("cholesky", "inv", "pinv", "det", "qr", "eigh", "solve", "svd"):
                fn = getattr(la, nm, None)
                if fn is not None:
                    self.linalg_map[fn] = nm
        self.bernoulli_funcs = frozenset({torch.bernoulli, torch.Tensor.bernoulli, torch.Tensor.bernoulli_})
        self.multinomial_funcs = frozenset({torch.multinomial, torch.Tensor.multinomial})
        fft_mod = getattr(torch, "fft", None)
        self.fft_map = {}
        if fft_mod is not None:
            for nm in ("fft", "ifft", "fft2", "ifft2", "fftn", "ifftn", "rfft", "irfft"):
                fn = getattr(fft_mod, nm, None)
                if fn is not None:
                    self.fft_map[fn] = nm


_AUTOGRAD_OPS_CACHE: Optional[Dict[str, Any]] = None
_TABLES_CACHE: Optional[_DispatchTables] = None


def _get_cached_state(torch: Any, F: Any):
    global _AUTOGRAD_OPS_CACHE, _TABLES_CACHE
    if _AUTOGRAD_OPS_CACHE is None:
        _AUTOGRAD_OPS_CACHE = make_autograd_ops(torch)
    if _TABLES_CACHE is None:
        _TABLES_CACHE = _DispatchTables(torch, F)
    return _AUTOGRAD_OPS_CACHE, _TABLES_CACHE


def create_synop_dispatch_mode(
    stats: Optional[ReinterpretationStats] = None,
    *,
    strict_compute: bool = False,
):
    """Creates a `torch.overrides.TorchFunctionMode` reinterpreting compute ops onto SynOP Rust."""
    import torch
    import torch.nn.functional as F
    from torch.overrides import TorchFunctionMode

    st = stats if stats is not None else ReinterpretationStats()
    ag_ops, tables = _get_cached_state(torch, F)

    class SynopTorchDispatchMode(TorchFunctionMode):
        def __init__(self) -> None:
            super().__init__()
            self.stats = st
            self._active_depth = 0

        def _run_native(self, fn: Callable[[], Any]) -> Any:
            self._active_depth += 1
            try:
                return fn()
            finally:
                self._active_depth -= 1

        def __torch_function__(self, func, types, args=(), kwargs=None):
            if kwargs is None:
                kwargs = {}
            if self._active_depth > 0:
                return func(*args, **kwargs)

            fname = getattr(func, "__name__", str(func))
            grad_needed = torch.is_grad_enabled() and (
                _any_requires_grad(args, torch) or _any_requires_grad(tuple(kwargs.values()), torch)
            )

            res = handle_nn_op(self, func, fname, args, kwargs, grad_needed, ag_ops, tables, torch, F, _NOT_HANDLED)
            if res is not _NOT_HANDLED:
                return res

            res = handle_math_op(self, func, fname, args, kwargs, grad_needed, ag_ops, tables, torch, F, _NOT_HANDLED)
            if res is not _NOT_HANDLED:
                return res

            res = handle_extended_op(self, func, fname, args, kwargs, grad_needed, ag_ops, tables, torch, F, _NOT_HANDLED)
            if res is not _NOT_HANDLED:
                return res

            if fname in _METADATA_OP_NAMES or not any(_is_floating_pt(a, torch) for a in args):
                self.stats.record_metadata()
            else:
                if strict_compute:
                    raise NotImplementedError(f"SynOP strict reinterpretation: unmapped compute op '{fname}'")
                self.stats.record_unmapped(fname)

            return self._run_native(lambda: func(*args, **kwargs))

    return SynopTorchDispatchMode()


__all__ = ["ReinterpretationStats", "create_synop_dispatch_mode"]
