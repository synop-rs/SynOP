"""Hub-Backed Surgical Source-to-Source AST Rewriter (`SourceRewriter`).

Preserves complex host dynamic control flow (`if`/`elif`/`else`, `for`, `while`,
KV-cache branching, MoE routing, `ModuleList`, tuple/dict returns, helper methods)
from the original `.py` source while routing EVERY framework layer, tensor op,
keyword argument, in-place purification, and RNG lift through the Rust SynOP Central
Hub (`synop._core.translate`: `RewriteRegistry`).
"""

from __future__ import annotations

import ast
import copy
import difflib
import json
from dataclasses import dataclass, field
from typing import Any

from synop._core import translate as _core_translate
from synop.l5_domains.translate.ast_ingest import (
    _attr_chain,
    _find_primary_model_class,
    _parse_layer_call,
    detect_source_dialect,
)

_FRAMEWORK_IMPORT_ROOTS = frozenset(
    {
        "torch",
        "jax",
        "flax",
        "transformers",
        "synop",
    }
)

_FRAMEWORK_CALL_ROOTS = frozenset(
    {
        "torch",
        "nn",
        "F",
        "jax",
        "jnp",
        "jnn",
        "nnx",
        "flax",
        "snn",
        "sc",
        "synop",
    }
)

_TENSOR_METHODS = frozenset(
    {
        "add_",
        "sub_",
        "mul_",
        "relu_",
        "silu_",
        "gelu_",
        "tanh_",
        "sigmoid_",
        "relu",
        "silu",
        "gelu",
        "tanh",
        "sigmoid",
        "softmax",
        "log_softmax",
        "sum",
        "mean",
        "max",
        "argmax",
        "reshape",
        "view",
        "transpose",
        "permute",
        "squeeze",
        "unsqueeze",
        "clamp",
        "clip",
        "sqrt",
        "rsqrt",
        "exp",
        "log",
        "abs",
    }
)

_DATA_DEP_TEST_TOKENS = frozenset(
    {
        "sum",
        "mean",
        "max",
        "min",
        "any",
        "all",
        "item",
        "argmax",
        "norm",
        "sum_dim",
        "mean_dim",
    }
)


@dataclass
class SourceRewriteReceipt:
    """Auditable receipt emitted by Hub-backed surgical source rewriting."""

    model_name: str
    source_dialect: str
    target_dialect: str
    file_extension: str
    code: str
    original_source: str
    diff: str
    dynamic_control_flow_detected: bool
    canonical_ops_used: list[str] = field(default_factory=list)
    rewrite_log: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    syntax_valid: bool | None = None
    weight_plan_json: str = ""
    weight_remap_script: str = ""
    weight_entry_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": "rewrite",
            "model_name": self.model_name,
            "source_dialect": self.source_dialect,
            "target_dialect": self.target_dialect,
            "file_extension": self.file_extension,
            "dynamic_control_flow_detected": self.dynamic_control_flow_detected,
            "canonical_ops_used": self.canonical_ops_used,
            "rewrite_count": len(self.rewrite_log),
            "warnings": self.warnings,
            "syntax_valid": self.syntax_valid,
            "weight_entry_count": self.weight_entry_count,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        lines = [
            f"# SynOP Central Hub Surgical Source Rewrite Receipt: `{self.model_name}`",
            "",
            f"- **Route**: `{self.source_dialect}` -> **SynOP Hub RewriteRegistry** -> `{self.target_dialect}`",
            f"- **Dynamic Control Flow Preserved**: `{self.dynamic_control_flow_detected}`",
            f"- **Hub Rewrites Applied**: `{len(self.rewrite_log)}` across `{len(self.canonical_ops_used)}` canonical ops",
            f"- **Syntax Verified**: `{self.syntax_valid}`",
            f"- **Weight Entries**: `{self.weight_entry_count}`",
        ]
        if self.warnings:
            lines.append("\n## Warnings")
            for w in self.warnings:
                lines.append(f"- {w}")
        return "\n".join(lines) + "\n"


def has_dynamic_control_flow(source: str) -> bool:
    """Returns `True` when `source` contains host control flow or complex container logic
    (`if`, `for`, `while`, `ModuleList`, multi-value `tuple`/`dict` returns, etc.) that
    benefits from surgical source rewriting rather than flat static SSA lowering.
    """
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(
            node,
            (
                ast.If,
                ast.For,
                ast.While,
                ast.IfExp,
                ast.Try,
                ast.Break,
                ast.Continue,
                ast.ListComp,
                ast.DictComp,
                ast.GeneratorExp,
            ),
        ):
            return True
        if isinstance(node, ast.Call):
            short = _attr_chain(node.func).rsplit(".", 1)[-1]
            if short in ("ModuleList", "Sequential"):
                return True
        if isinstance(node, ast.Return) and isinstance(node.value, (ast.Tuple, ast.Dict, ast.List)):
            return True
    return False


def _expr_from_dotted(dotted: str) -> ast.expr:
    """Builds an AST Name/Attribute chain from a dotted path like `'jnp.concatenate'`."""
    return ast.parse(dotted, mode="eval").body


def _is_framework_import(node: ast.stmt) -> bool:
    if isinstance(node, ast.Import):
        return any(a.name.split(".")[0] in _FRAMEWORK_IMPORT_ROOTS for a in node.names)
    if isinstance(node, ast.ImportFrom):
        if node.module and node.module.split(".")[0] in _FRAMEWORK_IMPORT_ROOTS:
            return True
    return False


def _is_super_init_stmt(stmt: ast.stmt) -> bool:
    if not isinstance(stmt, ast.Expr) or not isinstance(stmt.value, ast.Call):
        return False
    func = stmt.value.func
    if (
        isinstance(func, ast.Attribute)
        and func.attr == "__init__"
        and isinstance(func.value, ast.Call)
        and isinstance(func.value.func, ast.Name)
        and func.value.func.id == "super"
    ):
        return True
    return False


def _looks_data_dependent_condition(test: ast.expr) -> bool:
    """Heuristic detecting tensor-value-dependent conditions (e.g. `x.sum() > 0`) that break `jax.jit`."""
    for sub in ast.walk(test):
        if isinstance(sub, ast.Call):
            short = _attr_chain(sub.func).rsplit(".", 1)[-1]
            if short in _DATA_DEP_TEST_TOKENS:
                return True
    return False


def _extract_layers_for_weight_plan(
    tree: ast.Module,
    source_dialect: str,
    model_name: str,
    target_dialect: str,
) -> tuple[str, str, int]:
    """Extracts declared layers from `__init__`/`setup` (including `ModuleList` list comprehensions)
    and asks the Rust SynOP hub to build a matching `WeightRemapPlan` and remap script.
    """
    cls = _find_primary_model_class(tree)
    if cls is None:
        return "", "", 0

    layers: list[dict[str, Any]] = []
    seen: set[str] = set()
    const_env: dict[str, Any] = {}

    for stmt in cls.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name in ("__init__", "setup"):
            args = stmt.args.args
            defaults = stmt.args.defaults
            offset = len(args) - len(defaults)
            for i, d_node in enumerate(defaults):
                if isinstance(d_node, ast.Constant):
                    const_env[args[offset + i].arg] = d_node.value
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                    tgt = sub.targets[0]
                    if (
                        isinstance(tgt, ast.Attribute)
                        and isinstance(tgt.value, ast.Name)
                        and tgt.value.id == "self"
                        and isinstance(sub.value, ast.Call)
                    ):
                        callee_short = _attr_chain(sub.value.func).rsplit(".", 1)[-1]
                        # Unroll simple `nn.ModuleList([nn.Linear(...) for _ in range(N)])`
                        if callee_short == "ModuleList" and sub.value.args:
                            arg0 = sub.value.args[0]
                            if isinstance(arg0, ast.ListComp) and isinstance(arg0.elt, ast.Call):
                                count = 1
                                for gen in arg0.generators:
                                    if (
                                        isinstance(gen.iter, ast.Call)
                                        and _attr_chain(gen.iter.func) == "range"
                                        and gen.iter.args
                                    ):
                                        r_arg = gen.iter.args[0]
                                        if isinstance(r_arg, ast.Constant) and isinstance(r_arg.value, int):
                                            count = max(1, min(r_arg.value, 64))
                                        elif isinstance(r_arg, ast.Name) and isinstance(const_env.get(r_arg.id), int):
                                            count = max(1, min(int(const_env[r_arg.id]), 64))
                                for idx in range(count):
                                    lname = f"{tgt.attr}.{idx}"
                                    spec, _ = _parse_layer_call(lname, arg0.elt, const_env)
                                    if spec is not None and spec["kind"] != "custom" and lname not in seen:
                                        layers.append(spec)
                                        seen.add(lname)
                            continue
                        spec, _ = _parse_layer_call(tgt.attr, sub.value, const_env)
                        if spec is not None and spec["kind"] != "custom" and tgt.attr not in seen:
                            layers.append(spec)
                            seen.add(tgt.attr)

    if not layers:
        return "", "", 0

    ir_dict = {
        "schema_version": 1,
        "name": model_name,
        "source_dialect": source_dialect,
        "architecture_family": "dynamic_rewritten_module",
        "inputs": [{"name": "x", "shape": [-1, 1], "dtype": "f32"}],
        "outputs": [{"name": "out", "shape": [-1, 1], "dtype": "f32"}],
        "layers": layers,
        "nodes": [],
        "params": [],
        "metadata": {"rewritten_by": "synop.translate.source_rewriter"},
        "rewrites": [],
    }
    plan_info = _core_translate.build_weight_remap_plan_json(json.dumps(ir_dict), target_dialect)
    return (
        plan_info["plan_json"],
        plan_info["python_script"],
        int(plan_info["entry_count"]),
    )


class _HubAstRewriter(ast.NodeTransformer):
    """Surgically rewrites a Python AST into `target_dialect` using Rust Hub `RewriteRegistry`."""

    def __init__(self, source_dialect: str, target_dialect: str) -> None:
        self.source_dialect = source_dialect
        self.target_dialect = target_dialect
        self.preamble: dict[str, Any] = _core_translate.dialect_preamble_info(target_dialect)
        self.rewrite_log: list[dict[str, Any]] = []
        self.canonical_ops_used: set[str] = set()
        self.warnings: list[str] = []
        self.inline_notes: list[str] = []
        self._rng_counter = 0
        self._pending_prefix_stmts: list[ast.stmt] = []
        self._method_used_rng = False
        self._jax_target = target_dialect in ("jax_flax_linen", "jax_flax_nnx", "jax_pure")

    def _log(
        self,
        line: int | None,
        original: str,
        canonical_op: str,
        rewritten: str,
        kind: str = "hub_op_rewrite",
    ) -> None:
        self.canonical_ops_used.add(canonical_op)
        self.rewrite_log.append(
            {
                "line": line or 0,
                "kind": kind,
                "original": original,
                "canonical_op": canonical_op,
                "rewritten": rewritten,
            }
        )

    def _rewrite_keywords(
        self,
        canonical_op: str,
        keywords: list[ast.keyword],
        extra_kwargs: dict[str, str],
    ) -> list[ast.keyword]:
        new_kws: list[ast.keyword] = []
        present: set[str] = set()
        for kw in keywords:
            val = self.visit(kw.value)
            if kw.arg is None:
                new_kws.append(ast.keyword(arg=None, value=val))
                continue
            proj = _core_translate.translate_kwarg_through_hub(
                self.source_dialect,
                canonical_op,
                kw.arg,
                self.target_dialect,
            )
            if proj["dropped"] or proj["target_kwarg"] is None:
                continue
            target_arg = proj["target_kwarg"]
            present.add(target_arg)
            new_kws.append(ast.keyword(arg=target_arg, value=val))

        for ek, ev in extra_kwargs.items():
            if ek not in present:
                new_kws.append(ast.keyword(arg=ek, value=ast.parse(ev, mode="eval").body))
        return new_kws

    def _rewrite_stmt_list(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        out: list[ast.stmt] = []
        for stmt in stmts:
            saved_prefix = self._pending_prefix_stmts
            self._pending_prefix_stmts = []
            res = self.visit(stmt)
            out.extend(self._pending_prefix_stmts)
            self._pending_prefix_stmts = saved_prefix
            if res is None:
                continue
            if isinstance(res, list):
                out.extend(res)
            else:
                out.append(res)
        return out

    def visit_Module(self, node: ast.Module) -> ast.Module:
        kept_body: list[ast.stmt] = []
        docstring_stmt: ast.stmt | None = None
        future_stmts: list[ast.stmt] = []

        for idx, stmt in enumerate(node.body):
            if (
                idx == 0
                and isinstance(stmt, ast.Expr)
                and isinstance(stmt.value, ast.Constant)
                and isinstance(stmt.value.value, str)
            ):
                docstring_stmt = stmt
                continue
            if isinstance(stmt, ast.ImportFrom) and stmt.module == "__future__":
                future_stmts.append(stmt)
                continue
            if _is_framework_import(stmt):
                continue
            kept_body.append(stmt)

        preamble_stmts = [ast.parse(imp).body[0] for imp in self.preamble["imports"]]
        rewritten_rest = self._rewrite_stmt_list(kept_body)

        new_body: list[ast.stmt] = []
        if docstring_stmt is not None:
            new_body.append(docstring_stmt)
        new_body.extend(future_stmts)
        new_body.extend(preamble_stmts)
        new_body.extend(rewritten_rest)
        node.body = new_body
        return node

    def visit_ClassDef(self, node: ast.ClassDef) -> ast.ClassDef:
        # Rewrite base classes matching a known framework module
        base_str = self.preamble["base_class"]
        new_bases: list[ast.expr] = []
        replaced_framework_base = False
        for b in node.bases:
            b_chain = _attr_chain(b)
            if any(tok in b_chain for tok in ("Module", "PreTrainedModel")):
                replaced_framework_base = True
                if base_str:
                    new_bases.append(_expr_from_dotted(base_str))
            else:
                new_bases.append(self.visit(b))
        if not replaced_framework_base and base_str and any(
            isinstance(s, ast.FunctionDef) and s.name in ("forward", "__call__") for s in node.body
        ):
            new_bases.append(_expr_from_dotted(base_str))
        node.bases = new_bases

        # Collect __init__ defaults as dataclass fields if targeting Flax Linen `setup(self)`
        linen_fields: list[ast.stmt] = []
        if self.target_dialect == "jax_flax_linen":
            for stmt in node.body:
                if isinstance(stmt, ast.FunctionDef) and stmt.name == "__init__":
                    non_self = [a for a in stmt.args.args if a.arg != "self"]
                    defaults = stmt.args.defaults
                    offset = len(non_self) - len(defaults)
                    for idx, arg in enumerate(non_self):
                        if arg.arg == "rngs":
                            continue
                        default_expr = defaults[idx - offset] if idx >= offset else ast.Constant(value=0)
                        ann = arg.annotation or ast.Name(id="int", ctx=ast.Load())
                        linen_fields.append(
                            ast.AnnAssign(
                                target=ast.Name(id=arg.arg, ctx=ast.Store()),
                                annotation=ann,
                                value=copy.deepcopy(default_expr),
                                simple=1,
                            )
                        )

        node.body = linen_fields + self._rewrite_stmt_list(node.body)
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.FunctionDef:
        is_init = node.name in ("__init__", "setup")
        is_fwd = node.name in ("forward", "__call__")

        if is_init:
            node.name = self.preamble["init_method"]
            if self.target_dialect == "jax_flax_linen":
                # Flax Linen setup(self) takes no extra args; references to init params become self.<param>
                param_names = {a.arg for a in node.args.args if a.arg != "self"}
                node.args.args = [ast.arg(arg="self")]
                node.args.defaults = []
                node.args.kwonlyargs = []
                node.args.kw_defaults = []
                # Rewrite param references inside setup body to `self.<param>`
                node.body = _ParamToSelfAttr(param_names).visit_stmts(node.body)
            elif self.preamble["needs_rngs_in_init"]:
                all_arg_names = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
                if "rngs" not in all_arg_names:
                    node.args.kwonlyargs.append(
                        ast.arg(arg="rngs", annotation=_expr_from_dotted("nnx.Rngs"))
                    )
                    node.args.kw_defaults.append(None)
            else:
                # Strip Flax NNX `rngs` param when translating away from NNX
                node.args.args = [a for a in node.args.args if a.arg != "rngs"]
                if len(node.args.defaults) > max(0, len(node.args.args) - 1):
                    node.args.defaults = node.args.defaults[-(len(node.args.args) - 1) :]
                kept_kw: list[ast.arg] = []
                kept_kw_def: list[ast.expr | None] = []
                for ka, kd in zip(node.args.kwonlyargs, node.args.kw_defaults):
                    if ka.arg != "rngs":
                        kept_kw.append(ka)
                        kept_kw_def.append(kd)
                node.args.kwonlyargs = kept_kw
                node.args.kw_defaults = kept_kw_def

            # Remove `super().__init__()` when target doesn't inherit from torch.nn.Module / PreTrainedModel
            if self.target_dialect not in ("pytorch", "huggingface"):
                node.body = [s for s in node.body if not _is_super_init_stmt(s)]
                if not node.body:
                    node.body = [ast.Pass()]

        if is_fwd:
            node.name = self.preamble["forward_method"]

        prev_rng = self._method_used_rng
        self._method_used_rng = False
        node.body = self._rewrite_stmt_list(node.body)

        # If stateful RNG was lifted to JAX inside this method, ensure `rng_key=None` parameter exists
        if self._method_used_rng and self._jax_target:
            all_arg_names = {a.arg for a in node.args.args} | {a.arg for a in node.args.kwonlyargs}
            if "rng_key" not in all_arg_names:
                node.args.kwonlyargs.append(ast.arg(arg="rng_key"))
                node.args.kw_defaults.append(ast.Constant(value=None))
                guard = ast.parse(
                    "if rng_key is None:\n    rng_key = jax.random.PRNGKey(0)"
                ).body[0]
                node.body.insert(0, guard)

        self._method_used_rng = prev_rng
        return node

    def visit_If(self, node: ast.If) -> ast.If:
        if self._jax_target and _looks_data_dependent_condition(node.test):
            cond_src = ast.unparse(node.test)
            msg = (
                f"line {getattr(node, 'lineno', 0)}: data-dependent branch `if {cond_src}:` "
                "preserved from source; under `jax.jit`, consider replacing with `jax.lax.cond`"
            )
            self.warnings.append(msg)
            self.inline_notes.append(f"# [SynOP-Hub WARN] {msg}")
        node.test = self.visit(node.test)
        node.body = self._rewrite_stmt_list(node.body)
        node.orelse = self._rewrite_stmt_list(node.orelse)
        return node

    def visit_For(self, node: ast.For) -> ast.For:
        node.iter = self.visit(node.iter)
        node.body = self._rewrite_stmt_list(node.body)
        node.orelse = self._rewrite_stmt_list(node.orelse)
        return node

    def visit_While(self, node: ast.While) -> ast.While:
        if self._jax_target:
            msg = (
                f"line {getattr(node, 'lineno', 0)}: `while` loop preserved; under `jax.jit`, "
                "consider `jax.lax.while_loop` if loop bound is traced"
            )
            self.warnings.append(msg)
            self.inline_notes.append(f"# [SynOP-Hub WARN] {msg}")
        node.test = self.visit(node.test)
        node.body = self._rewrite_stmt_list(node.body)
        node.orelse = self._rewrite_stmt_list(node.orelse)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.stmt:
        """Purifies in-place `x += y`, `x -= y`, `x *= y` into pure functional SSA via Rust Hub."""
        sym = (
            "+="
            if isinstance(node.op, ast.Add)
            else "-="
            if isinstance(node.op, ast.Sub)
            else "*="
            if isinstance(node.op, ast.Mult)
            else None
        )
        rhs = self.visit(node.value)
        if sym is None:
            node.value = rhs
            return node

        rule = _core_translate.translate_symbol_through_hub(
            self.source_dialect, sym, self.target_dialect
        )
        if rule is None:
            node.value = rhs
            return node

        lhs_load = copy.deepcopy(node.target)
        if isinstance(lhs_load, ast.Name):
            lhs_load.ctx = ast.Load()
        elif isinstance(lhs_load, ast.Attribute):
            lhs_load.ctx = ast.Load()
        elif isinstance(lhs_load, ast.Subscript):
            lhs_load.ctx = ast.Load()

        if rule["call_style"] == "binary_infix":
            bin_op: ast.operator = (
                ast.Add()
                if rule["style_tag"] == "+"
                else ast.Sub()
                if rule["style_tag"] == "-"
                else ast.Mult()
            )
            value_expr: ast.expr = ast.BinOp(left=lhs_load, op=bin_op, right=rhs)
        else:
            value_expr = ast.Call(
                func=_expr_from_dotted(rule["target_expr"]),
                args=[lhs_load, rhs],
                keywords=[],
            )

        assign = ast.Assign(targets=[node.target], value=value_expr)
        ast.copy_location(assign, node)
        self._log(
            getattr(node, "lineno", 0),
            sym,
            rule["canonical_op"],
            ast.unparse(assign),
            kind="inplace_to_ssa",
        )
        return assign

    def visit_Expr(self, node: ast.Expr) -> ast.stmt:
        """Purifies standalone in-place method calls like `h.relu_()` or `h.add_(delta)` into `h = ...`."""
        if (
            isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Attribute)
            and isinstance(node.value.func.value, ast.Name)
            and node.value.func.attr in ("relu_", "silu_", "gelu_", "tanh_", "sigmoid_", "add_", "sub_", "mul_")
        ):
            recv_name = node.value.func.value.id
            rewritten_call = self.visit(node.value)
            assign = ast.Assign(
                targets=[ast.Name(id=recv_name, ctx=ast.Store())],
                value=rewritten_call,
            )
            ast.copy_location(assign, node)
            return assign
        node.value = self.visit(node.value)
        return node

    def visit_Call(self, node: ast.Call) -> ast.expr:
        callee = _attr_chain(node.func)

        # Special source unwrap: SynOP Python `sc.activation(x, "silu")` -> translate `"silu"` via Hub!
        if callee == "sc.activation" and len(node.args) >= 2 and isinstance(node.args[1], ast.Constant):
            act_name = str(node.args[1].value)
            rule = _core_translate.translate_symbol_through_hub(
                self.source_dialect, act_name, self.target_dialect
            )
            if rule is not None:
                arg0 = self.visit(node.args[0])
                return self._build_call_from_rule(node, callee, rule, [arg0], [])

        # Case A: Framework-qualified call (`nn.Linear`, `F.silu`, `torch.cat`, `jnp.concatenate`, `snn.Linear`, ...)
        root = callee.split(".", 1)[0] if callee else ""
        if root in _FRAMEWORK_CALL_ROOTS:
            rule = _core_translate.translate_symbol_through_hub(
                self.source_dialect, callee, self.target_dialect
            )
            if rule is not None:
                args = [self.visit(a) for a in node.args]
                return self._build_call_from_rule(node, callee, rule, args, node.keywords)

        # Case B: Tensor method call (`x.mean(...)`, `h.relu_()`, `h.add_(y)`, `x.transpose(1, 2)`, ...)
        if (
            isinstance(node.func, ast.Attribute)
            and node.func.attr in _TENSOR_METHODS
            and not (isinstance(node.func.value, ast.Name) and node.func.value.id in ("self", "super"))
            and root not in _FRAMEWORK_CALL_ROOTS
        ):
            method = node.func.attr
            rule = _core_translate.translate_symbol_through_hub(
                self.source_dialect, method, self.target_dialect
            )
            if rule is not None:
                recv = self.visit(node.func.value)
                other_args = [self.visit(a) for a in node.args]
                return self._build_call_from_rule(
                    node,
                    f".{method}",
                    rule,
                    [recv] + other_args,
                    node.keywords,
                )

        # Default: preserve user/self call untouched while visiting children
        node.func = self.visit(node.func)
        node.args = [self.visit(a) for a in node.args]
        node.keywords = [
            ast.keyword(arg=kw.arg, value=self.visit(kw.value)) for kw in node.keywords
        ]
        return node

    def _build_call_from_rule(
        self,
        orig_node: ast.Call,
        orig_label: str,
        rule: dict[str, Any],
        args: list[ast.expr],
        keywords: list[ast.keyword],
    ) -> ast.expr:
        canonical_op: str = rule["canonical_op"]
        call_style: str = rule["call_style"]
        target_expr: str = rule["target_expr"]
        extra_kwargs: dict[str, str] = rule["extra_kwargs"]
        line = getattr(orig_node, "lineno", 0)

        if rule.get("note"):
            note_msg = f"line {line} ({canonical_op}): {rule['note']}"
            if note_msg not in self.warnings:
                self.warnings.append(note_msg)

        # 1. Binary infix (`x.add_(y)` -> `x + y`)
        if call_style == "binary_infix" and len(args) >= 2:
            op: ast.operator = (
                ast.Add()
                if rule["style_tag"] == "+"
                else ast.Sub()
                if rule["style_tag"] == "-"
                else ast.Mult()
            )
            res: ast.expr = ast.BinOp(left=args[0], op=op, right=args[1])
            self._log(
                line,
                orig_label,
                canonical_op,
                ast.unparse(res),
                kind="inplace_to_ssa" if rule["purifies_inplace"] else "hub_op_rewrite",
            )
            return res

        # 2. SynOP Python activation (`sc.activation(x, "silu")`)
        if call_style == "synop_activation":
            tag = rule["style_tag"] or "silu"
            res = ast.Call(
                func=_expr_from_dotted(target_expr),
                args=[args[0], ast.Constant(value=tag)] if args else [ast.Constant(value=tag)],
                keywords=[],
            )
            self._log(
                line,
                orig_label,
                canonical_op,
                ast.unparse(res),
                kind="inplace_to_ssa" if rule["purifies_inplace"] else "hub_op_rewrite",
            )
            return res

        # 3. Stateful RNG lifting (`torch.randn` -> `jax.random.normal(subkey, shape)` or `sc.randn_philox`)
        if call_style == "rng_split":
            self._method_used_rng = True
            self._rng_counter += 1
            if self._jax_target:
                subkey_name = f"_synop_subkey_{self._rng_counter}"
                split_stmt = ast.parse(
                    f"rng_key, {subkey_name} = jax.random.split(rng_key)"
                ).body[0]
                self._pending_prefix_stmts.append(split_stmt)
                if canonical_op == "synop::rng::randn_like" and args:
                    shape_arg: ast.expr = ast.Attribute(value=args[0], attr="shape", ctx=ast.Load())
                elif len(args) == 1 and isinstance(args[0], (ast.Tuple, ast.List)):
                    shape_arg = args[0]
                else:
                    shape_arg = ast.Tuple(elts=args, ctx=ast.Load())
                res = ast.Call(
                    func=_expr_from_dotted(target_expr),
                    args=[ast.Name(id=subkey_name, ctx=ast.Load()), shape_arg],
                    keywords=[],
                )
            else:
                # SynOP Python Philox RNG
                if canonical_op == "synop::rng::randn_like" and args:
                    res = ast.Call(
                        func=_expr_from_dotted(target_expr),
                        args=[args[0]],
                        keywords=[ast.keyword(arg="seed", value=ast.Constant(value=42 + self._rng_counter))],
                    )
                else:
                    shape_expr = (
                        args[0]
                        if len(args) == 1 and isinstance(args[0], (ast.List, ast.Tuple))
                        else ast.List(elts=args, ctx=ast.Load())
                    )
                    res = ast.Call(
                        func=_expr_from_dotted(target_expr),
                        args=[shape_expr],
                        keywords=[ast.keyword(arg="seed", value=ast.Constant(value=42 + self._rng_counter))],
                    )
            self._log(line, orig_label, canonical_op, ast.unparse(res), kind="stateful_rng_to_philox")
            return res

        # 4. Special positional adjustment for Flax Linen `nn.Dense(features)` vs `nn.Linear(in, out)`
        adjusted_args = list(args)
        if canonical_op == "synop::layer::linear" and self.target_dialect == "jax_flax_linen":
            if len(adjusted_args) >= 2:
                adjusted_args = adjusted_args[1:]

        # 5. Reshape/view `x.view(b, s, d)` -> `jnp.reshape(x, (b, s, d))` / `torch.reshape(x, (b, s, d))`
        if canonical_op == "synop::op::reshape" and len(adjusted_args) > 2:
            adjusted_args = [
                adjusted_args[0],
                ast.Tuple(elts=adjusted_args[1:], ctx=ast.Load()),
            ]

        new_kws = self._rewrite_keywords(canonical_op, keywords, extra_kwargs)
        res = ast.Call(
            func=_expr_from_dotted(target_expr),
            args=adjusted_args,
            keywords=new_kws,
        )
        self._log(
            line,
            orig_label,
            canonical_op,
            target_expr,
            kind="inplace_to_ssa" if rule["purifies_inplace"] else "hub_op_rewrite",
        )
        return res


class _ParamToSelfAttr(ast.NodeTransformer):
    """Rewrites references to `__init__` parameter names into `self.<param>` for Flax Linen `setup`."""

    def __init__(self, param_names: set[str]) -> None:
        self.param_names = param_names

    def visit_stmts(self, stmts: list[ast.stmt]) -> list[ast.stmt]:
        return [self.visit(s) for s in stmts]

    def visit_Name(self, node: ast.Name) -> ast.expr:
        if isinstance(node.ctx, ast.Load) and node.id in self.param_names:
            return ast.Attribute(
                value=ast.Name(id="self", ctx=ast.Load()),
                attr=node.id,
                ctx=ast.Load(),
            )
        return node


def _emit_rust_structural_skeleton(
    tree: ast.Module,
    model_name: str,
    source_dialect: str,
    rewriter: _HubAstRewriter,
) -> str:
    """Translates a dynamic Python model class into a structural Rust `synop_nn`/`synop_compute`
    skeleton preserving `if`/`for` blocks while explicitly flagging uninferable expressions.
    """
    cls = _find_primary_model_class(tree)
    lines = [
        f"// Generated by SynOP Hub Surgical SourceRewriter (source: {source_dialect} -> target: synop_rust)",
        "use synop_compute::{ComputeContext, DenseTensor};",
        "use synop_nn as snn;",
        "",
        f"pub struct {model_name} {{",
    ]
    if cls is not None:
        for stmt in cls.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name in ("__init__", "setup"):
                for sub in stmt.body:
                    if isinstance(sub, ast.Assign) and len(sub.targets) == 1:
                        tgt = sub.targets[0]
                        if (
                            isinstance(tgt, ast.Attribute)
                            and isinstance(tgt.value, ast.Name)
                            and tgt.value.id == "self"
                        ):
                            rhs_str = ast.unparse(sub.value)
                            lines.append(f"    pub {tgt.attr}: /* TODO(synop-hub): infer from `{rhs_str}` */ snn::Linear,")
    lines.append("}")
    lines.append("")
    lines.append(f"impl {model_name} {{")
    lines.append("    pub fn forward(&self, ctx: &ComputeContext, x: &DenseTensor) -> DenseTensor {")
    if cls is not None:
        for stmt in cls.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name in ("forward", "__call__"):
                _render_rust_stmts(stmt.body, lines, indent=8, source_dialect=source_dialect, rewriter=rewriter)
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines) + "\n"


def _render_rust_stmts(
    stmts: list[ast.stmt],
    out: list[str],
    indent: int,
    source_dialect: str,
    rewriter: _HubAstRewriter,
) -> None:
    pad = " " * indent
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            cond = ast.unparse(stmt.test)
            out.append(f"{pad}if {cond} {{")
            _render_rust_stmts(stmt.body, out, indent + 4, source_dialect, rewriter)
            if stmt.orelse:
                out.append(f"{pad}}} else {{")
                _render_rust_stmts(stmt.orelse, out, indent + 4, source_dialect, rewriter)
            out.append(f"{pad}}}")
        elif isinstance(stmt, ast.For):
            tgt = ast.unparse(stmt.target)
            it = ast.unparse(stmt.iter)
            out.append(f"{pad}for {tgt} in {it} {{")
            _render_rust_stmts(stmt.body, out, indent + 4, source_dialect, rewriter)
            out.append(f"{pad}}}")
        elif isinstance(stmt, ast.AugAssign):
            tgt = ast.unparse(stmt.target)
            rhs = ast.unparse(stmt.value)
            sym = "+" if isinstance(stmt.op, ast.Add) else "-" if isinstance(stmt.op, ast.Sub) else "*"
            out.append(f"{pad}let {tgt} = {tgt} {sym} {rhs}; // purified in-place -> SSA")
            rewriter._log(getattr(stmt, "lineno", 0), f"{sym}=", "synop::inplace::add", f"let {tgt} = ...", "inplace_to_ssa")
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            tgt = ast.unparse(stmt.targets[0])
            rhs = ast.unparse(stmt.value)
            out.append(f"{pad}let {tgt} = {rhs}; // TODO(synop-hub): verify Rust types")
        elif isinstance(stmt, ast.Return) and stmt.value is not None:
            out.append(f"{pad}return {ast.unparse(stmt.value)};")
        else:
            out.append(f"{pad}// TODO(synop-hub): {ast.unparse(stmt)}")


def rewrite_source(
    source: str,
    target: str,
    *,
    source_dialect: str | None = None,
    model_name: str | None = None,
    verify_syntax: bool = True,
) -> SourceRewriteReceipt:
    """Surgically rewrites `source` into `target` through the Rust SynOP Central Hub
    (`RewriteRegistry`), preserving dynamic control flow (`if`, `for`, `while`, KV-cache,
    tuple/dict returns) while normalizing all layers, ops, kwargs, in-place mutations, and RNG.
    """
    src_dialect = source_dialect or detect_source_dialect(source)
    preamble = _core_translate.dialect_preamble_info(target)
    canonical_target: str = preamble["dialect"]
    orig_tree = ast.parse(source)
    cls = _find_primary_model_class(orig_tree)
    resolved_name = model_name or (cls.name if cls is not None else "SynopRewrittenModel")
    dynamic_detected = has_dynamic_control_flow(source)

    weight_plan_json, weight_remap_script, weight_count = _extract_layers_for_weight_plan(
        orig_tree, src_dialect, resolved_name, canonical_target
    )

    rewriter = _HubAstRewriter(src_dialect, canonical_target)
    if canonical_target == "synop_rust":
        rewritten_code = _emit_rust_structural_skeleton(
            orig_tree, resolved_name, src_dialect, rewriter
        )
        file_ext = "rs"
        syntax_ok: bool | None = None
    else:
        transformed_tree = rewriter.visit(copy.deepcopy(orig_tree))
        ast.fix_missing_locations(transformed_tree)
        body_code = ast.unparse(transformed_tree)
        header_lines = [
            f'"""Surgically rewritten via SynOP Central Hub ({src_dialect} -> {canonical_target})."""',
        ]
        if rewriter.inline_notes:
            header_lines.extend(rewriter.inline_notes)
        rewritten_code = "\n".join(header_lines) + "\n\n" + body_code + "\n"
        file_ext = "py"
        syntax_ok = None
        if verify_syntax:
            parsed = ast.parse(rewritten_code, filename=f"<{resolved_name}.{canonical_target}.py>")
            compile(parsed, f"<{resolved_name}.{canonical_target}.py>", "exec")
            syntax_ok = True

    diff_text = "".join(
        difflib.unified_diff(
            source.splitlines(keepends=True),
            rewritten_code.splitlines(keepends=True),
            fromfile=f"{resolved_name}.{src_dialect}.py",
            tofile=f"{resolved_name}.{canonical_target}.{file_ext}",
        )
    )

    return SourceRewriteReceipt(
        model_name=resolved_name,
        source_dialect=src_dialect,
        target_dialect=canonical_target,
        file_extension=file_ext,
        code=rewritten_code,
        original_source=source,
        diff=diff_text,
        dynamic_control_flow_detected=dynamic_detected,
        canonical_ops_used=sorted(rewriter.canonical_ops_used),
        rewrite_log=rewriter.rewrite_log,
        warnings=rewriter.warnings,
        syntax_valid=syntax_ok,
        weight_plan_json=weight_plan_json,
        weight_remap_script=weight_remap_script,
        weight_entry_count=weight_count,
    )


__all__ = [
    "SourceRewriteReceipt",
    "has_dynamic_control_flow",
    "rewrite_source",
]
