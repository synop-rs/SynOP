"""Pure-Python AST frontend lowering PyTorch, HuggingFace, JAX/Flax (Linen & NNX),
and SynOP Python source code into SynOP Central Hub Canonical IR JSON.

Zero external dependencies (uses Python stdlib `ast` & `json` only).
Every external framework model is normalized into `SynopCanonicalModel` JSON
(schema_version=1), flagging in-place mutations (`inplace_flagged`) and stateful
RNG (`random_normal` with empty `prng_key`) so Rust's `DialectVerifier` explicitly
purifies and audits them at the SynOP Central Hub.
"""

from __future__ import annotations

import ast
import json
from typing import Any

CANONICAL_IR_SCHEMA_VERSION = 1


def _attr_chain(node: ast.AST) -> str:
    """Flattens an AST Attribute/Name expression into a dotted string."""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _attr_chain(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _const_eval(node: ast.AST | None, env: dict[str, Any]) -> Any:
    """Safely evaluates constant literals, simple arithmetic, and known init/field constants."""
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Name) and node.value.id in ("self", "config", "cfg"):
            if node.attr in env:
                return env[node.attr]
        chain = _attr_chain(node)
        if chain in env:
            return env[chain]
        return None
    if isinstance(node, ast.UnaryOp):
        v = _const_eval(node.operand, env)
        if isinstance(v, (int, float)):
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
        return None
    if isinstance(node, ast.BinOp):
        lhs = _const_eval(node.left, env)
        rhs = _const_eval(node.right, env)
        if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
            if isinstance(node.op, ast.Add):
                return lhs + rhs
            if isinstance(node.op, ast.Sub):
                return lhs - rhs
            if isinstance(node.op, ast.Mult):
                return lhs * rhs
            if isinstance(node.op, ast.FloorDiv) and rhs != 0:
                return int(lhs // rhs)
            if isinstance(node.op, ast.Div) and rhs != 0:
                return lhs / rhs
        return None
    if isinstance(node, (ast.Tuple, ast.List)):
        items = [_const_eval(e, env) for e in node.elts]
        if all(x is not None for x in items):
            return list(items)
    return None


def _as_int(val: Any, default: int) -> int:
    if isinstance(val, bool):
        return default
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        return int(val)
    return default


def _as_float(val: Any, default: float) -> float:
    if isinstance(val, bool):
        return default
    if isinstance(val, (int, float)):
        return float(val)
    return default


def _as_bool(val: Any, default: bool) -> bool:
    if isinstance(val, bool):
        return val
    return default


def detect_source_dialect(source: str) -> str:
    """Detects the source ML framework dialect from imports, base classes, and idioms."""
    tree = ast.parse(source)
    imports: set[str] = set()
    bases: set[str] = set()
    has_compact = False

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imports.add(alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.add(node.module)
                for alias in node.names:
                    imports.add(f"{node.module}.{alias.name}")
        elif isinstance(node, ast.ClassDef):
            for b in node.bases:
                bases.add(_attr_chain(b))
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    for dec in item.decorator_list:
                        if "compact" in _attr_chain(dec):
                            has_compact = True

    joined_imports = " ".join(sorted(imports))
    joined_bases = " ".join(sorted(bases))

    if "flax.nnx" in joined_imports or "nnx.Module" in joined_bases:
        return "jax_flax_nnx"
    if "flax.linen" in joined_imports or "flax" in joined_imports or has_compact:
        return "jax_flax_linen"
    if "transformers" in joined_imports or "PreTrainedModel" in joined_bases:
        return "huggingface"
    if "synop.nn" in joined_imports or "synop.compute" in joined_imports or "synop" in imports:
        return "synop_python"
    if "jax.numpy" in joined_imports or "jax" in imports:
        return "jax_pure"
    return "pytorch"


def _kw_map(call: ast.Call, env: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for kw in call.keywords:
        if kw.arg is not None:
            out[kw.arg] = _const_eval(kw.value, env)
    return out


def _pos_args(call: ast.Call, env: dict[str, Any]) -> list[Any]:
    return [_const_eval(a, env) for a in call.args]


def _parse_layer_call(
    layer_name: str,
    call: ast.Call,
    env: dict[str, Any],
    inferred_in_dim: int | None = None,
) -> tuple[dict[str, Any] | None, int | None]:
    """Converts a constructor Call AST into a canonical LayerSpec dict + inferred out_dim."""
    callee = _attr_chain(call.func)
    short = callee.rsplit(".", 1)[-1]
    pos = _pos_args(call, env)
    kw = _kw_map(call, env)

    # Linear / Flax Dense / NNX Linear / SynOP Linear
    if short in ("Linear", "Dense"):
        if short == "Dense":
            # flax.linen.Dense(features, use_bias=True)
            out_f = _as_int(kw.get("features", pos[0] if len(pos) > 0 else None), 0)
            in_f = _as_int(
                kw.get("in_features", inferred_in_dim if inferred_in_dim is not None else out_f),
                out_f,
            )
            bias = _as_bool(kw.get("use_bias", kw.get("bias", True)), True)
        else:
            in_f = _as_int(kw.get("in_features", pos[0] if len(pos) > 0 else None), 0)
            out_f = _as_int(kw.get("out_features", pos[1] if len(pos) > 1 else None), 0)
            bias = _as_bool(
                kw.get(
                    "bias",
                    kw.get("use_bias", pos[2] if len(pos) > 2 else True),
                ),
                True,
            )
        if in_f > 0 and out_f > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "linear",
                    "in_features": in_f,
                    "out_features": out_f,
                    "bias": bias,
                },
                out_f,
            )
        return None, inferred_in_dim

    # Embedding / Flax Embed / NNX Embed
    if short in ("Embedding", "Embed"):
        vocab = _as_int(
            kw.get("num_embeddings", kw.get("num_embeddings", kw.get("vocab_size", pos[0] if len(pos) > 0 else None))),
            0,
        )
        dim = _as_int(
            kw.get("embedding_dim", kw.get("features", kw.get("embed_dim", pos[1] if len(pos) > 1 else None))),
            0,
        )
        if vocab > 0 and dim > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "embedding",
                    "vocab_size": vocab,
                    "embed_dim": dim,
                },
                dim,
            )
        return None, inferred_in_dim

    # RmsNorm
    if short in ("RMSNorm", "RmsNorm", "SynopRmsNorm"):
        raw_dim = kw.get("normalized_shape", kw.get("dim", kw.get("num_features", pos[0] if len(pos) > 0 else None)))
        if isinstance(raw_dim, list) and raw_dim:
            raw_dim = raw_dim[-1]
        dim = _as_int(raw_dim, inferred_in_dim or 0)
        eps = _as_float(kw.get("eps", kw.get("epsilon", pos[1] if len(pos) > 1 else 1e-6)), 1e-6)
        if dim > 0:
            return ({"name": layer_name, "kind": "rmsnorm", "dim": dim, "eps": eps}, dim)
        return None, inferred_in_dim

    # LayerNorm
    if short == "LayerNorm":
        raw_dim = kw.get("normalized_shape", kw.get("dim", kw.get("num_features", pos[0] if len(pos) > 0 else None)))
        if isinstance(raw_dim, list) and raw_dim:
            raw_dim = raw_dim[-1]
        dim = _as_int(raw_dim, inferred_in_dim or 0)
        eps = _as_float(kw.get("eps", kw.get("epsilon", 1e-5)), 1e-5)
        affine = _as_bool(kw.get("elementwise_affine", kw.get("use_scale", True)), True)
        if dim > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "layernorm",
                    "dim": dim,
                    "eps": eps,
                    "elementwise_affine": affine,
                },
                dim,
            )
        return None, inferred_in_dim

    # GroupNorm
    if short == "GroupNorm":
        num_groups = _as_int(kw.get("num_groups", pos[0] if len(pos) > 0 else None), 0)
        num_channels = _as_int(kw.get("num_channels", pos[1] if len(pos) > 1 else inferred_in_dim), 0)
        eps = _as_float(kw.get("eps", kw.get("epsilon", 1e-5)), 1e-5)
        if num_groups > 0 and num_channels > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "groupnorm",
                    "num_groups": num_groups,
                    "num_channels": num_channels,
                    "eps": eps,
                },
                num_channels,
            )
        return None, inferred_in_dim

    # Conv2d / Flax Conv
    if short in ("Conv2d", "Conv"):
        if short == "Conv":
            # Flax nn.Conv(features, kernel_size=(3,3)) or nnx.Conv(in_features, out_features, kernel_size=...)
            if len(pos) >= 3 or "in_features" in kw:
                in_c = _as_int(kw.get("in_features", pos[0] if len(pos) > 0 else None), 0)
                out_c = _as_int(kw.get("out_features", pos[1] if len(pos) > 1 else None), 0)
                ks = kw.get("kernel_size", pos[2] if len(pos) > 2 else (3, 3))
            else:
                out_c = _as_int(kw.get("features", pos[0] if len(pos) > 0 else None), 0)
                in_c = _as_int(inferred_in_dim, out_c)
                ks = kw.get("kernel_size", pos[1] if len(pos) > 1 else (3, 3))
            stride = kw.get("strides", kw.get("stride", (1, 1)))
            pad = kw.get("padding", (0, 0))
            bias = _as_bool(kw.get("use_bias", kw.get("bias", True)), True)
        else:
            in_c = _as_int(kw.get("in_channels", pos[0] if len(pos) > 0 else None), 0)
            out_c = _as_int(kw.get("out_channels", pos[1] if len(pos) > 1 else None), 0)
            ks = kw.get("kernel_size", pos[2] if len(pos) > 2 else 3)
            stride = kw.get("stride", pos[3] if len(pos) > 3 else 1)
            pad = kw.get("padding", pos[4] if len(pos) > 4 else 0)
            bias = _as_bool(kw.get("bias", True), True)

        def _pair(v: Any, d: int) -> tuple[int, int]:
            if isinstance(v, list) and len(v) >= 2:
                return _as_int(v[0], d), _as_int(v[1], d)
            if isinstance(v, int):
                return v, v
            return d, d

        kh, kw_v = _pair(ks, 3)
        sh, sw = _pair(stride, 1)
        ph, pw = _pair(pad, 0)
        if in_c > 0 and out_c > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "conv2d",
                    "in_channels": in_c,
                    "out_channels": out_c,
                    "kernel_h": kh,
                    "kernel_w": kw_v,
                    "stride_h": sh,
                    "stride_w": sw,
                    "pad_h": ph,
                    "pad_w": pw,
                    "bias": bias,
                },
                out_c,
            )
        return None, inferred_in_dim

    # MultiHeadAttention
    if short in ("MultiheadAttention", "MultiHeadAttention", "SynopMultiHeadAttention"):
        hidden = _as_int(kw.get("embed_dim", kw.get("hidden_size", pos[0] if len(pos) > 0 else None)), 0)
        heads = _as_int(kw.get("num_heads", pos[1] if len(pos) > 1 else None), 0)
        kv_heads = _as_int(kw.get("num_kv_heads", heads), heads)
        head_dim = _as_int(kw.get("head_dim", hidden // heads if heads > 0 else 0), 0)
        rope_theta = _as_float(kw.get("rope_theta", 10000.0), 10000.0)
        causal = _as_bool(kw.get("causal", True), True)
        bias = _as_bool(kw.get("bias", True), True)
        if hidden > 0 and heads > 0 and head_dim > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "mha",
                    "hidden_size": hidden,
                    "num_heads": heads,
                    "num_kv_heads": kv_heads,
                    "head_dim": head_dim,
                    "rope_theta": rope_theta,
                    "causal": causal,
                    "bias": bias,
                },
                hidden,
            )
        return None, inferred_in_dim

    # SwiGLU / GELU MLP helpers
    if short in ("SwiGluMlp", "SynopSwiGluMlp"):
        hidden = _as_int(kw.get("hidden_size", pos[0] if len(pos) > 0 else None), 0)
        inter = _as_int(kw.get("intermediate_size", pos[1] if len(pos) > 1 else None), 0)
        bias = _as_bool(kw.get("bias", False), False)
        if hidden > 0 and inter > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "swiglu_mlp",
                    "hidden_size": hidden,
                    "intermediate_size": inter,
                    "bias": bias,
                },
                hidden,
            )
        return None, inferred_in_dim

    if short in ("GeluMlp", "SynopGeluMlp"):
        hidden = _as_int(kw.get("hidden_size", pos[0] if len(pos) > 0 else None), 0)
        inter = _as_int(kw.get("intermediate_size", pos[1] if len(pos) > 1 else None), 0)
        bias = _as_bool(kw.get("bias", True), True)
        if hidden > 0 and inter > 0:
            return (
                {
                    "name": layer_name,
                    "kind": "gelu_mlp",
                    "hidden_size": hidden,
                    "intermediate_size": inter,
                    "bias": bias,
                },
                hidden,
            )
        return None, inferred_in_dim

    # Dropout
    if short == "Dropout":
        p = _as_float(kw.get("p", kw.get("rate", pos[0] if len(pos) > 0 else 0.0)), 0.0)
        return ({"name": layer_name, "kind": "dropout", "p": p}, inferred_in_dim)

    # Known non-layer attribute constructors (skip)
    if short in ("Parameter", "ModuleList", "Sequential", "Rngs", "list", "dict", "set"):
        return None, inferred_in_dim

    # Unknown custom layer — surface explicitly as `custom` so DialectVerifier warns
    attrs = {k: str(v) for k, v in kw.items() if v is not None}
    return (
        {
            "name": layer_name,
            "kind": "custom",
            "op_name": callee or short or "UnknownLayer",
            "attrs": attrs,
        },
        inferred_in_dim,
    )


def _find_primary_model_class(tree: ast.Module) -> ast.ClassDef | None:
    classes = [n for n in tree.body if isinstance(n, ast.ClassDef)]
    if not classes:
        return None
    # Prefer a class that inherits from a known Module / PreTrainedModel base, or defines forward/__call__
    for cls in reversed(classes):
        base_names = {_attr_chain(b) for b in cls.bases}
        methods = {f.name for f in cls.body if isinstance(f, ast.FunctionDef)}
        if any(
            tok in b
            for b in base_names
            for tok in ("Module", "PreTrainedModel")
        ) or ("forward" in methods or "__call__" in methods):
            return cls
    return classes[-1]


class _ForwardLowerer:
    """Lowers Python `forward` / `__call__` AST statements into pure SSA `IrNode`s."""

    def __init__(
        self,
        layers: list[dict[str, Any]],
        layer_names: set[str],
        const_env: dict[str, Any],
        input_names: list[str],
        default_dim: int | None = None,
    ) -> None:
        self.layers = layers
        self.layer_names = layer_names
        self.const_env = const_env
        self.nodes: list[dict[str, Any]] = []
        self.ssa_env: dict[str, str] = {name: name for name in input_names}
        self._counter = 0
        self._inline_counter = 0
        self.current_dim: int | None = default_dim

    def _fresh_id(self, hint: str = "v") -> str:
        clean = "".join(c if c.isalnum() or c == "_" else "_" for c in hint).strip("_") or "v"
        if clean[0].isdigit():
            clean = f"v_{clean}"
        nid = f"{clean}_{self._counter}"
        self._counter += 1
        return nid

    def _emit(
        self,
        op_fields: dict[str, Any],
        inputs: list[str],
        hint: str = "v",
    ) -> str:
        nid = self._fresh_id(hint)
        node: dict[str, Any] = {
            "id": nid,
            "inputs": inputs,
            "output_shape": [],
            "output_dtype": "f32",
            "mask_safe": False,
        }
        node.update(op_fields)
        self.nodes.append(node)
        return nid

    def _resolve_var(self, name: str) -> str:
        return self.ssa_env.get(name, name)

    def _lower_expr(self, expr: ast.AST) -> str:
        if isinstance(expr, ast.Name):
            return self._resolve_var(expr.id)

        if isinstance(expr, ast.BinOp):
            # Scalar multiply -> scale op
            if isinstance(expr.op, ast.Mult):
                rc = _const_eval(expr.right, self.const_env)
                lc = _const_eval(expr.left, self.const_env)
                if isinstance(rc, (int, float)) and not isinstance(rc, bool):
                    a = self._lower_expr(expr.left)
                    return self._emit({"op": "scale", "factor": float(rc)}, [a], "scale")
                if isinstance(lc, (int, float)) and not isinstance(lc, bool):
                    b = self._lower_expr(expr.right)
                    return self._emit({"op": "scale", "factor": float(lc)}, [b], "scale")

            lhs = self._lower_expr(expr.left)
            rhs = self._lower_expr(expr.right)
            if isinstance(expr.op, ast.Add):
                return self._emit({"op": "add"}, [lhs, rhs], "add")
            if isinstance(expr.op, ast.Sub):
                return self._emit({"op": "sub"}, [lhs, rhs], "sub")
            if isinstance(expr.op, ast.Mult):
                return self._emit({"op": "mul"}, [lhs, rhs], "mul")
            if isinstance(expr.op, ast.MatMult):
                return self._emit({"op": "matmul", "transpose_b": False}, [lhs, rhs], "matmul")
            return self._emit(
                {"op": "custom", "name": type(expr.op).__name__, "attrs": {}},
                [lhs, rhs],
                "binop",
            )

        if isinstance(expr, ast.Call):
            return self._lower_call(expr)

        raise ValueError(f"Unsupported AST expression in forward: {ast.dump(expr)}")

    def _lower_call(self, call: ast.Call) -> str:
        # Case 1: Inline Flax @nn.compact call: nn.Dense(32, name="fc1")(x)
        if isinstance(call.func, ast.Call):
            ctor_call = call.func
            kw = _kw_map(ctor_call, self.const_env)
            explicit_name = kw.get("name")
            if isinstance(explicit_name, str) and explicit_name:
                lname = explicit_name
            else:
                short = _attr_chain(ctor_call.func).rsplit(".", 1)[-1].lower() or "layer"
                lname = f"{short}_{self._inline_counter}"
                self._inline_counter += 1
            spec, out_dim = _parse_layer_call(lname, ctor_call, self.const_env, self.current_dim)
            if spec is not None and lname not in self.layer_names:
                self.layers.append(spec)
                self.layer_names.add(lname)
                if out_dim is not None:
                    self.current_dim = out_dim
            arg_id = self._lower_expr(call.args[0]) if call.args else next(iter(self.ssa_env.values()))
            return self._emit({"op": "call_layer", "layer_name": lname}, [arg_id], lname)

        callee = _attr_chain(call.func)
        kw = _kw_map(call, self.const_env)

        # Case 2: self.<layer>(x)
        if callee.startswith("self."):
            attr_path = callee[len("self.") :]
            if attr_path in self.layer_names:
                arg_id = self._lower_expr(call.args[0]) if call.args else next(iter(self.ssa_env.values()))
                # Update tracked dimension if known
                for l in self.layers:
                    if l["name"] == attr_path:
                        if l["kind"] == "linear":
                            self.current_dim = l["out_features"]
                        elif l["kind"] == "embedding":
                            self.current_dim = l["embed_dim"]
                        elif l["kind"] in ("rmsnorm", "layernorm"):
                            self.current_dim = l["dim"]
                return self._emit({"op": "call_layer", "layer_name": attr_path}, [arg_id], attr_path)

        # Case 3: Method call on a tensor variable: x.relu_(), x.add_(y), x.reshape(...), x.transpose(...)
        if isinstance(call.func, ast.Attribute) and isinstance(call.func.value, ast.Name):
            recv_name = call.func.value.id
            method = call.func.attr
            if recv_name in self.ssa_env:
                recv_id = self._resolve_var(recv_name)
                if method in ("relu_", "silu_", "gelu_", "tanh_", "sigmoid_"):
                    nid = self._emit({"op": "inplace_flagged", "original_op": method}, [recv_id], method.rstrip("_"))
                    self.ssa_env[recv_name] = nid
                    return nid
                if method in ("add_", "sub_", "mul_"):
                    other = self._lower_expr(call.args[0]) if call.args else recv_id
                    nid = self._emit({"op": "inplace_flagged", "original_op": method}, [recv_id, other], method.rstrip("_"))
                    self.ssa_env[recv_name] = nid
                    return nid
                if method in ("silu", "gelu", "relu", "tanh", "sigmoid"):
                    return self._emit({"op": method}, [recv_id], method)
                if method == "softmax":
                    dim = _as_int(kw.get("dim", _const_eval(call.args[0], self.const_env) if call.args else -1), -1)
                    return self._emit({"op": "softmax", "dim": dim}, [recv_id], "softmax")
                if method == "log_softmax":
                    dim = _as_int(kw.get("dim", _const_eval(call.args[0], self.const_env) if call.args else -1), -1)
                    return self._emit({"op": "log_softmax", "dim": dim}, [recv_id], "log_softmax")
                if method in ("reshape", "view"):
                    raw_args = _pos_args(call, self.const_env)
                    if len(raw_args) == 1 and isinstance(raw_args[0], list):
                        shape = [_as_int(v, -1) for v in raw_args[0]]
                    else:
                        shape = [_as_int(v, -1) for v in raw_args]
                    return self._emit({"op": "reshape", "shape": shape}, [recv_id], "reshape")
                if method == "transpose":
                    raw_args = _pos_args(call, self.const_env)
                    d0 = _as_int(raw_args[0] if len(raw_args) > 0 else -2, -2)
                    d1 = _as_int(raw_args[1] if len(raw_args) > 1 else -1, -1)
                    return self._emit({"op": "transpose", "dim0": d0, "dim1": d1}, [recv_id], "transpose")

        short = callee.rsplit(".", 1)[-1]

        # Case 4: Stateful RNG (torch.randn / torch.randn_like / np.random.randn) -> lifted by Rust DialectVerifier!
        if short in ("randn", "randn_like", "normal"):
            if short == "randn_like" and call.args:
                ref_id = self._lower_expr(call.args[0])
                shape = [-1, self.current_dim] if self.current_dim else [-1, 1]
                return self._emit({"op": "random_normal", "prng_key": "", "shape": shape}, [ref_id], "randn")
            raw_args = _pos_args(call, self.const_env)
            if len(raw_args) == 1 and isinstance(raw_args[0], list):
                shape = [_as_int(v, 1) for v in raw_args[0]]
            elif raw_args and all(isinstance(v, int) for v in raw_args):
                shape = [int(v) for v in raw_args]
            else:
                shape = [1, self.current_dim or 1]
            # JAX random.normal(key, shape) has explicit key
            prng_key = ""
            if "jax.random" in callee or "random.normal" in callee:
                prng_key = _attr_chain(call.args[0]) if call.args else ""
                if len(call.args) >= 2:
                    sh_val = _const_eval(call.args[1], self.const_env)
                    if isinstance(sh_val, list):
                        shape = [_as_int(v, 1) for v in sh_val]
            return self._emit({"op": "random_normal", "prng_key": prng_key, "shape": shape}, [], "randn")

        # Case 5: SynOP Python `sc.activation(x, "silu")`
        if short == "activation" and len(call.args) >= 2:
            arg_id = self._lower_expr(call.args[0])
            act_name = str(_const_eval(call.args[1], self.const_env) or "silu").lower()
            if act_name in ("silu", "gelu", "relu", "tanh", "sigmoid"):
                return self._emit({"op": act_name}, [arg_id], act_name)

        # Case 6: Standard functional activations & math ops across PyTorch / JAX / SynOP
        if short in ("silu", "swish"):
            a = self._lower_expr(call.args[0])
            return self._emit({"op": "silu"}, [a], "silu")
        if short == "gelu":
            a = self._lower_expr(call.args[0])
            return self._emit({"op": "gelu"}, [a], "gelu")
        if short == "relu":
            a = self._lower_expr(call.args[0])
            return self._emit({"op": "relu"}, [a], "relu")
        if short == "tanh":
            a = self._lower_expr(call.args[0])
            return self._emit({"op": "tanh"}, [a], "tanh")
        if short == "sigmoid":
            a = self._lower_expr(call.args[0])
            return self._emit({"op": "sigmoid"}, [a], "sigmoid")
        if short == "softmax":
            a = self._lower_expr(call.args[0])
            dim = _as_int(kw.get("dim", kw.get("axis", -1)), -1)
            return self._emit({"op": "softmax", "dim": dim}, [a], "softmax")
        if short == "log_softmax":
            a = self._lower_expr(call.args[0])
            dim = _as_int(kw.get("dim", kw.get("axis", -1)), -1)
            return self._emit({"op": "log_softmax", "dim": dim}, [a], "log_softmax")
        if short in ("add", "sub", "mul") and len(call.args) >= 2:
            a = self._lower_expr(call.args[0])
            b = self._lower_expr(call.args[1])
            return self._emit({"op": short}, [a, b], short)
        if short == "matmul" and len(call.args) >= 2:
            a = self._lower_expr(call.args[0])
            b = self._lower_expr(call.args[1])
            tb = _as_bool(kw.get("transpose_b", False), False)
            return self._emit({"op": "matmul", "transpose_b": tb}, [a, b], "matmul")
        if short in ("swapaxes", "transpose") and len(call.args) >= 3:
            a = self._lower_expr(call.args[0])
            d0 = _as_int(_const_eval(call.args[1], self.const_env), -2)
            d1 = _as_int(_const_eval(call.args[2], self.const_env), -1)
            return self._emit({"op": "transpose", "dim0": d0, "dim1": d1}, [a], "transpose")
        if short == "reshape" and len(call.args) >= 2:
            a = self._lower_expr(call.args[0])
            sh = _const_eval(call.args[1], self.const_env)
            shape = [_as_int(v, -1) for v in sh] if isinstance(sh, list) else [-1]
            return self._emit({"op": "reshape", "shape": shape}, [a], "reshape")

        # Fallback: record as explicit CustomOp so DialectVerifier audits it
        lowered_args = [self._lower_expr(a) for a in call.args if isinstance(a, (ast.Name, ast.Call, ast.BinOp))]
        attrs = {k: str(v) for k, v in kw.items() if v is not None}
        return self._emit(
            {"op": "custom", "name": callee or short or "unknown_call", "attrs": attrs},
            lowered_args,
            "custom",
        )

    def lower_body(self, stmts: list[ast.stmt]) -> str | None:
        last_id: str | None = None
        for stmt in stmts:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
                var_name = stmt.targets[0].id
                # Pure alias assignment `residual = x` does not emit a redundant node
                if isinstance(stmt.value, ast.Name) and stmt.value.id in self.ssa_env:
                    self.ssa_env[var_name] = self.ssa_env[stmt.value.id]
                    last_id = self.ssa_env[var_name]
                else:
                    nid = self._lower_expr(stmt.value)
                    self.ssa_env[var_name] = nid
                    last_id = nid
            elif isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
                # In-place mutation: `x += h`, `x -= h`, `x *= h` -> flagged for DialectVerifier!
                var_name = stmt.target.id
                lhs = self._resolve_var(var_name)
                rhs = self._lower_expr(stmt.value)
                op_sym = (
                    "+="
                    if isinstance(stmt.op, ast.Add)
                    else "-="
                    if isinstance(stmt.op, ast.Sub)
                    else "*="
                    if isinstance(stmt.op, ast.Mult)
                    else "inplace_op"
                )
                nid = self._emit({"op": "inplace_flagged", "original_op": op_sym}, [lhs, rhs], "inplace")
                self.ssa_env[var_name] = nid
                last_id = nid
            elif isinstance(stmt, ast.Expr):
                if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                    continue  # docstring
                last_id = self._lower_expr(stmt.value)
            elif isinstance(stmt, ast.Return):
                if stmt.value is not None:
                    last_id = self._lower_expr(stmt.value)
                return last_id
        return last_id


def ingest_python_source(
    source: str,
    source_dialect: str | None = None,
    model_name: str | None = None,
    input_dim: int | None = None,
) -> dict[str, Any]:
    """Parses Python model source (`PyTorch`, `HuggingFace`, `JAX Flax Linen/NNX`, `SynOP Python`)
    into a canonical `SynopCanonicalModel` dictionary conforming to `CANONICAL_IR_SCHEMA_VERSION=1`.
    """
    tree = ast.parse(source)
    dialect = source_dialect or detect_source_dialect(source)
    cls = _find_primary_model_class(tree)
    if cls is None:
        raise ValueError("No model class found in Python source")

    resolved_name = model_name or cls.name

    # Collect class-level constant annotations/defaults (e.g. Flax Linen dataclass fields)
    const_env: dict[str, Any] = {}
    for stmt in cls.body:
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is not None:
            v = _const_eval(stmt.value, const_env)
            if v is not None:
                const_env[stmt.target.id] = v
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            v = _const_eval(stmt.value, const_env)
            if v is not None:
                const_env[stmt.targets[0].id] = v

    # Extract defaults from __init__ or setup
    init_fn: ast.FunctionDef | None = None
    forward_fn: ast.FunctionDef | None = None
    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef):
            if stmt.name in ("__init__", "setup") and init_fn is None:
                init_fn = stmt
            elif stmt.name in ("forward", "__call__") and forward_fn is None:
                forward_fn = stmt

    if init_fn is not None:
        args = init_fn.args.args
        defaults = init_fn.args.defaults
        offset = len(args) - len(defaults)
        for i, d_node in enumerate(defaults):
            arg_name = args[offset + i].arg
            val = _const_eval(d_node, const_env)
            if val is not None:
                const_env[arg_name] = val

    # Extract declared layers from __init__ / setup
    layers: list[dict[str, Any]] = []
    layer_names: set[str] = set()
    tracked_dim: int | None = input_dim
    if tracked_dim is None:
        for key in ("in_features", "in_dim", "hidden_size", "d_model", "dim"):
            if isinstance(const_env.get(key), int) and const_env[key] > 0:
                tracked_dim = int(const_env[key])
                break

    if init_fn is not None:
        for stmt in init_fn.body:
            if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                tgt = stmt.targets[0]
                # Track simple scalar attributes: self.hidden_size = hidden_size
                if (
                    isinstance(tgt, ast.Attribute)
                    and isinstance(tgt.value, ast.Name)
                    and tgt.value.id == "self"
                ):
                    if isinstance(stmt.value, ast.Call):
                        spec, out_dim = _parse_layer_call(tgt.attr, stmt.value, const_env, tracked_dim)
                        if spec is not None and tgt.attr not in layer_names:
                            layers.append(spec)
                            layer_names.add(tgt.attr)
                            if out_dim is not None:
                                tracked_dim = out_dim
                    else:
                        val = _const_eval(stmt.value, const_env)
                        if val is not None:
                            const_env[tgt.attr] = val

    # Determine input port name(s) and dimensions
    input_names: list[str] = ["x"]
    if forward_fn is not None:
        fwd_args = [a.arg for a in forward_fn.args.args if a.arg != "self"]
        # Filter out training/deterministic/rng flags
        tensor_args = [
            a
            for a in fwd_args
            if a not in ("training", "deterministic", "train", "rngs", "key", "prng_key", "return_dict")
        ]
        if tensor_args:
            input_names = tensor_args

    # Infer initial input dimension from first layer if not explicitly provided
    inferred_input_dim = input_dim
    if inferred_input_dim is None and layers:
        first = layers[0]
        if first["kind"] == "linear":
            inferred_input_dim = first["in_features"]
        elif first["kind"] in ("rmsnorm", "layernorm"):
            inferred_input_dim = first["dim"]
        elif first["kind"] == "conv2d":
            inferred_input_dim = first["in_channels"]
        elif first["kind"] in ("mha", "mla", "swiglu_mlp", "gelu_mlp", "moe", "ssm_mamba", "transformer_block"):
            inferred_input_dim = first["hidden_size"]
    if inferred_input_dim is None:
        for key in ("in_features", "in_dim", "hidden_size", "d_model", "dim"):
            if isinstance(const_env.get(key), int) and const_env[key] > 0:
                inferred_input_dim = int(const_env[key])
                break

    lowerer = _ForwardLowerer(
        layers=layers,
        layer_names=layer_names,
        const_env=const_env,
        input_names=input_names,
        default_dim=inferred_input_dim,
    )
    output_node_id: str | None = None
    if forward_fn is not None:
        output_node_id = lowerer.lower_body(forward_fn.body)

    # Re-check input dim in case layers were created inline via @nn.compact
    if inferred_input_dim is None and layers:
        first = layers[0]
        if first["kind"] == "linear":
            inferred_input_dim = first["in_features"]
        elif first["kind"] in ("rmsnorm", "layernorm"):
            inferred_input_dim = first["dim"]

    # Determine output dim from last layer
    inferred_output_dim = lowerer.current_dim or inferred_input_dim or 1
    if layers:
        last = layers[-1]
        if last["kind"] == "linear":
            inferred_output_dim = last["out_features"]
        elif last["kind"] in ("rmsnorm", "layernorm"):
            inferred_output_dim = last["dim"]
        elif last["kind"] == "embedding":
            inferred_output_dim = last["embed_dim"]

    first_is_embedding = bool(layers and layers[0]["kind"] == "embedding")
    in_shape = [-1, 1] if first_is_embedding else [-1, inferred_input_dim or 1]
    in_dtype = "i64" if first_is_embedding else "f32"

    inputs_ir = [
        {"name": name, "shape": in_shape, "dtype": in_dtype}
        for name in input_names
    ]
    out_name = output_node_id or (lowerer.nodes[-1]["id"] if lowerer.nodes else input_names[0])
    outputs_ir = [{"name": out_name, "shape": [-1, inferred_output_dim], "dtype": "f32"}]

    return {
        "schema_version": CANONICAL_IR_SCHEMA_VERSION,
        "name": resolved_name,
        "source_dialect": dialect,
        "architecture_family": "custom_module",
        "inputs": inputs_ir,
        "outputs": outputs_ir,
        "layers": layers,
        "nodes": lowerer.nodes,
        "params": [],
        "metadata": {
            "ingested_by": "synop.translate.ast_ingest",
            "source_class": cls.name,
        },
        "rewrites": [],
    }


def ingest_python_source_json(
    source: str,
    source_dialect: str | None = None,
    model_name: str | None = None,
    input_dim: int | None = None,
) -> str:
    """Same as `ingest_python_source`, returning strict JSON ready for the Rust SynOP hub."""
    return json.dumps(
        ingest_python_source(
            source,
            source_dialect=source_dialect,
            model_name=model_name,
            input_dim=input_dim,
        ),
        separators=(",", ":"),
    )
