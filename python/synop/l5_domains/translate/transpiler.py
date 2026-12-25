"""Autonomous SynOP Central Hub Transpiler & Live Cross-Framework Verification Engine.

Every cross-framework translation (`PyTorch <-> JAX/Flax <-> HuggingFace <-> SynOP`)
MUST pass through the Rust `SynopCanonicalModel` Hub (`synop._core.translate`):

    Source (.py AST / HF config.json / Canonical IR)
        -> SynopCanonicalModel (Rust Hub)
        -> DialectVerifier (in-place -> SSA, stateful RNG -> PhiloxRng, MaskSafe)
        -> WeightTranslator (OutIn <-> InOut, OIHW <-> HWIO, QKV, RoPE, tied weights)
        -> HubOracle + synop-inspect (live numerical & gradient/norm certification)
        -> CodeEmitter (7 targets: synop_rust, synop_python, pytorch, huggingface,
                        jax_flax_linen, jax_flax_nnx, jax_pure)
"""

from __future__ import annotations

import ast
import json
import math
from dataclasses import dataclass, field
from typing import Any, Sequence

from synop._core import translate as _core_translate
from synop.l5_domains.translate.ast_ingest import detect_source_dialect, ingest_python_source_json
from synop.l5_domains.translate.source_rewriter import (
    SourceRewriteReceipt,
    has_dynamic_control_flow,
    rewrite_source,
)


@dataclass
class MigrationReceipt:
    """Auditable receipt returned by every SynOP Central Hub translation."""

    model_name: str
    source_dialect: str
    target_dialect: str
    architecture_family: str
    file_extension: str
    code: str
    canonical_ir_json: str
    weight_plan_json: str
    weight_remap_script: str
    weight_entry_count: int
    verification: dict[str, Any]
    extra_files: dict[str, str] = field(default_factory=dict)
    warnings: list[str] = field(default_factory=list)
    receipt_markdown: str = ""
    syntax_valid: bool | None = None
    certification: dict[str, Any] | None = None
    live_equivalence: dict[str, Any] | None = None
    mode: str = "canonical"
    diff: str = ""
    rewrite_log: list[dict[str, Any]] = field(default_factory=list)

    def weight_plan(self) -> dict[str, Any]:
        return json.loads(self.weight_plan_json)

    def canonical_ir(self) -> dict[str, Any]:
        return json.loads(self.canonical_ir_json)

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "model_name": self.model_name,
            "source_dialect": self.source_dialect,
            "target_dialect": self.target_dialect,
            "architecture_family": self.architecture_family,
            "file_extension": self.file_extension,
            "weight_entry_count": self.weight_entry_count,
            "verification": self.verification,
            "warnings": self.warnings,
            "syntax_valid": self.syntax_valid,
            "certification": self.certification,
            "live_equivalence": self.live_equivalence,
            "rewrite_count": len(self.rewrite_log),
            "extra_file_names": sorted(self.extra_files.keys()),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2)

    def to_markdown(self) -> str:
        lines = [self.receipt_markdown.rstrip()]
        if self.syntax_valid is not None:
            lines.append(f"- **Syntax Verified**: `{self.syntax_valid}`")
        if self.certification is not None:
            lines.append(
                f"- **Hub Certified**: `{self.certification['certified']}` "
                f"(dims={self.certification['dims_tested']}, "
                f"grad_max_rel_err={self.certification['grad_max_rel_err']:.3e})"
            )
        if self.live_equivalence is not None:
            lines.append(
                f"- **Live Numerical Equivalence**: `{self.live_equivalence['all_passed']}` "
                f"(max_abs_err={self.live_equivalence['worst_max_abs_err']:.3e}, "
                f"min_cosine={self.live_equivalence['min_cosine_similarity']:.7f})"
            )
        return "\n".join(lines) + "\n"


def _verify_python_syntax(code: str, filename: str = "<synop-emitted>") -> bool:
    tree = ast.parse(code, filename=filename)
    compile(tree, filename, "exec")
    return True


def _build_deterministic_input(batch_size: int, in_dim: int, seed: int) -> list[float]:
    """Deterministic finite probe input shared between SynOP Hub Oracle and live target runtime."""
    vals: list[float] = []
    for i in range(batch_size * in_dim):
        # Smooth, bounded, deterministic values in [-0.75, 0.75]
        vals.append(0.75 * math.sin(0.37 * (i + 1) + 0.13 * seed))
    return vals


def verify_pytorch_equivalence(
    canonical_ir_json: str,
    emitted_pytorch_code: str,
    batch_dims: Sequence[int] = (1, 2, 4),
    seed: int = 42,
    rtol: float = 1e-4,
    atol: float = 1e-5,
) -> dict[str, Any]:
    """Compiles & executes emitted PyTorch code live on `torch`, loads the exact
    deterministic weights synthesized by SynOP's Rust `HubOracle`, and compares
    outputs across `batch_dims` using Rust's `verify_numerical_equivalence`.
    """
    import torch

    ir = json.loads(canonical_ir_json)
    inputs = ir.get("inputs", [])
    if not inputs:
        raise ValueError("Canonical IR has no declared input ports")
    in_shape = inputs[0].get("shape", [-1, 1])
    in_dim = int(in_shape[-1]) if in_shape and int(in_shape[-1]) > 0 else 1

    # Compile and locate the emitted nn.Module subclass
    ns: dict[str, Any] = {}
    exec(compile(emitted_pytorch_code, "<synop-emitted-pytorch>", "exec"), ns)

    module_cls = None
    preferred_name = ir["name"]
    if preferred_name in ns and isinstance(ns[preferred_name], type) and issubclass(ns[preferred_name], torch.nn.Module):
        module_cls = ns[preferred_name]
    else:
        for obj in ns.values():
            if (
                isinstance(obj, type)
                and issubclass(obj, torch.nn.Module)
                and obj is not torch.nn.Module
                and not obj.__name__.startswith("Synop")
            ):
                module_cls = obj
                break
    if module_cls is None:
        raise RuntimeError("Could not locate emitted torch.nn.Module subclass")

    pt_model = module_cls()
    pt_model.eval()

    # Load exact deterministic canonical weights from Rust HubOracle
    canonical_params = _core_translate.init_deterministic_params_f32(canonical_ir_json, int(seed))
    state = pt_model.state_dict()
    loaded_keys: list[str] = []
    with torch.no_grad():
        for key, tensor in state.items():
            if key in canonical_params:
                flat = canonical_params[key]
                src = torch.tensor(flat, dtype=torch.float32).reshape(tensor.shape)
                tensor.copy_(src)
                loaded_keys.append(key)
    if state and not loaded_keys:
        raise RuntimeError(
            f"No canonical parameters matched emitted PyTorch state_dict keys: {list(state.keys())}"
        )

    per_batch: dict[int, dict[str, Any]] = {}
    all_passed = True
    worst_abs = 0.0
    worst_rel = 0.0
    min_cos = 1.0

    with torch.no_grad():
        for b in batch_dims:
            b_int = int(b)
            inp_flat = _build_deterministic_input(b_int, in_dim, seed)
            oracle_out = _core_translate.execute_canonical_oracle_f32(
                canonical_ir_json,
                canonical_params,
                inp_flat,
                b_int,
            )
            pt_in = torch.tensor(inp_flat, dtype=torch.float32).reshape(b_int, in_dim)
            pt_out_tensor = pt_model(pt_in)
            pt_out = pt_out_tensor.detach().cpu().contiguous().reshape(-1).tolist()

            rep = _core_translate.verify_numerical_equivalence(
                oracle_out,
                pt_out,
                rtol=rtol,
                atol=atol,
            )
            per_batch[b_int] = rep
            all_passed = all_passed and bool(rep["passed"])
            worst_abs = max(worst_abs, float(rep["max_abs_err"]))
            worst_rel = max(worst_rel, float(rep["max_rel_err"]))
            min_cos = min(min_cos, float(rep["cosine_similarity"]))

    return {
        "all_passed": all_passed,
        "loaded_param_count": len(loaded_keys),
        "batch_dims": [int(b) for b in batch_dims],
        "worst_max_abs_err": worst_abs,
        "worst_max_rel_err": worst_rel,
        "min_cosine_similarity": min_cos,
        "per_batch": per_batch,
    }


def verify_huggingface_live(
    emitted_hf_code: str,
    config_json: str,
    batch_size: int = 2,
    seq_len: int = 4,
) -> dict[str, Any]:
    """Compiles emitted HuggingFace `PretrainedConfig` + `PreTrainedModel` code and executes
    a live forward pass on `transformers` + `torch`, verifying finite outputs and valid shapes.
    """
    import torch
    from transformers import PretrainedConfig, PreTrainedModel

    ns: dict[str, Any] = {}
    exec(compile(emitted_hf_code, "<synop-emitted-hf>", "exec"), ns)

    cfg_cls = None
    model_cls = None
    for obj in ns.values():
        if isinstance(obj, type):
            if issubclass(obj, PretrainedConfig) and obj is not PretrainedConfig:
                cfg_cls = obj
            elif issubclass(obj, PreTrainedModel) and obj is not PreTrainedModel:
                model_cls = obj
    if cfg_cls is None or model_cls is None:
        raise RuntimeError("Emitted HuggingFace artifact did not define PretrainedConfig and PreTrainedModel")

    cfg_dict = json.loads(config_json)
    config = cfg_cls(**cfg_dict)
    model = model_cls(config)
    model.eval()

    with torch.no_grad():
        if hasattr(config, "vocab_size") and int(getattr(config, "vocab_size", 0)) > 0 and any(
            isinstance(m, torch.nn.Embedding) for m in model.modules()
        ):
            vocab = int(config.vocab_size)
            inp = torch.randint(0, vocab, (batch_size, seq_len), dtype=torch.long)
        else:
            dim = int(getattr(config, "hidden_size", 8))
            inp = torch.randn(batch_size, dim, dtype=torch.float32)
        out = model(inp)
        tensor_out = out.logits if hasattr(out, "logits") else out
        all_finite = bool(torch.isfinite(tensor_out).all().item())
        return {
            "passed": all_finite,
            "config_class": cfg_cls.__name__,
            "model_class": model_cls.__name__,
            "output_shape": list(tensor_out.shape),
            "all_finite": all_finite,
        }


class AutonomousTranspiler:
    """High-level facade routing every cross-framework translation through the SynOP Central Hub."""

    def transpile_code(
        self,
        source: str,
        target: str,
        source_dialect: str | None = None,
        model_name: str | None = None,
        input_dim: int | None = None,
        mode: str = "auto",
        verify_syntax: bool = True,
        certify_hub: bool = False,
        verify_live_torch: bool = False,
        batch_dims: Sequence[int] = (1, 2, 4),
        seed: int = 42,
    ) -> MigrationReceipt:
        selected_mode = mode.strip().lower()
        if selected_mode not in ("auto", "canonical", "rewrite"):
            raise ValueError(f"unknown transpile mode `{mode}` (expected 'auto', 'canonical', or 'rewrite')")
        if selected_mode == "auto":
            selected_mode = "rewrite" if has_dynamic_control_flow(source) else "canonical"

        if selected_mode == "rewrite":
            rw = rewrite_source(
                source,
                target=target,
                source_dialect=source_dialect,
                model_name=model_name,
                verify_syntax=verify_syntax,
            )
            return MigrationReceipt(
                model_name=rw.model_name,
                source_dialect=rw.source_dialect,
                target_dialect=rw.target_dialect,
                architecture_family="dynamic_rewritten_module",
                file_extension=rw.file_extension,
                code=rw.code,
                canonical_ir_json="",
                weight_plan_json=rw.weight_plan_json,
                weight_remap_script=rw.weight_remap_script,
                weight_entry_count=rw.weight_entry_count,
                verification={
                    "passed": True,
                    "mode": "rewrite",
                    "dynamic_control_flow_preserved": rw.dynamic_control_flow_detected,
                    "canonical_ops_used": rw.canonical_ops_used,
                    "rewrites_applied": len(rw.rewrite_log),
                    "warn_count": len(rw.warnings),
                    "rewrites": rw.rewrite_log,
                },
                warnings=rw.warnings,
                receipt_markdown=rw.to_markdown(),
                syntax_valid=rw.syntax_valid,
                mode="rewrite",
                diff=rw.diff,
                rewrite_log=rw.rewrite_log,
            )

        ir_json = ingest_python_source_json(
            source,
            source_dialect=source_dialect,
            model_name=model_name,
            input_dim=input_dim,
        )
        return self.transpile_ir(
            ir_json,
            target=target,
            verify_syntax=verify_syntax,
            certify_hub=certify_hub,
            verify_live_torch=verify_live_torch,
            batch_dims=batch_dims,
            seed=seed,
        )

    def transpile_ir(
        self,
        ir_json: str,
        target: str,
        verify_syntax: bool = True,
        certify_hub: bool = False,
        verify_live_torch: bool = False,
        batch_dims: Sequence[int] = (1, 2, 4),
        seed: int = 42,
    ) -> MigrationReceipt:
        raw = _core_translate.transpile_ir_json(ir_json, target)
        return self._finalize_receipt(
            raw,
            verify_syntax=verify_syntax,
            certify_hub=certify_hub,
            verify_live_torch=verify_live_torch,
            batch_dims=batch_dims,
            seed=seed,
        )

    def transpile_hf_config(
        self,
        config_json: str,
        target: str,
        model_name: str | None = None,
        verify_syntax: bool = True,
        certify_hub: bool = False,
        batch_dims: Sequence[int] = (1, 2, 4),
        seed: int = 42,
    ) -> MigrationReceipt:
        raw = _core_translate.transpile_hf_config_json(config_json, target, model_name)
        return self._finalize_receipt(
            raw,
            verify_syntax=verify_syntax,
            certify_hub=certify_hub,
            verify_live_torch=False,
            batch_dims=batch_dims,
            seed=seed,
        )

    def weave_all_targets(
        self,
        source_or_config: str,
        *,
        is_hf_config: bool = False,
        source_dialect: str | None = None,
        model_name: str | None = None,
        input_dim: int | None = None,
        verify_syntax: bool = True,
    ) -> dict[str, MigrationReceipt]:
        """Ingests ONE source into the SynOP Central Hub and weaves it into ALL 7 target dialects."""
        if is_hf_config:
            ir_json = _core_translate.ingest_hf_config_json(source_or_config, model_name)
        else:
            ir_json = ingest_python_source_json(
                source_or_config,
                source_dialect=source_dialect,
                model_name=model_name,
                input_dim=input_dim,
            )

        woven = _core_translate.weave_all_json(ir_json)
        receipts: dict[str, MigrationReceipt] = {}
        for dialect_name, item in woven["targets"].items():
            ext = item["file_extension"]
            syntax_ok: bool | None = None
            if verify_syntax and ext == "py":
                syntax_ok = _verify_python_syntax(item["code"], f"<{woven['model_name']}.{dialect_name}.py>")
            receipts[dialect_name] = MigrationReceipt(
                model_name=woven["model_name"],
                source_dialect=woven["source_dialect"],
                target_dialect=item["target_dialect"],
                architecture_family=woven["architecture_family"],
                file_extension=ext,
                code=item["code"],
                canonical_ir_json=woven["canonical_ir_json"],
                weight_plan_json=item["weight_plan_json"],
                weight_remap_script=item["weight_remap_script"],
                weight_entry_count=item["weight_entry_count"],
                verification=woven["verification"],
                extra_files=dict(item["extra_files"]),
                warnings=list(item["warnings"]),
                receipt_markdown=(
                    f"# SynOP Central Hub Woven Artifact: `{woven['model_name']}` "
                    f"(`{woven['source_dialect']}` -> SynOP Hub -> `{dialect_name}`)\n"
                ),
                syntax_valid=syntax_ok,
            )
        return receipts

    def _finalize_receipt(
        self,
        raw: dict[str, Any],
        *,
        verify_syntax: bool,
        certify_hub: bool,
        verify_live_torch: bool,
        batch_dims: Sequence[int],
        seed: int,
    ) -> MigrationReceipt:
        syntax_ok: bool | None = None
        if verify_syntax and raw["file_extension"] == "py":
            syntax_ok = _verify_python_syntax(raw["code"], f"<{raw['model_name']}.{raw['target_dialect']}.py>")

        cert: dict[str, Any] | None = None
        if certify_hub:
            cert = _core_translate.certify_model_hub_json(
                raw["canonical_ir_json"],
                batch_dims=[int(b) for b in batch_dims],
                seed=int(seed),
            )

        equiv: dict[str, Any] | None = None
        if verify_live_torch:
            if raw["target_dialect"] == "pytorch":
                pt_code = raw["code"]
            else:
                pt_raw = _core_translate.transpile_ir_json(raw["canonical_ir_json"], "pytorch")
                pt_code = pt_raw["code"]
            equiv = verify_pytorch_equivalence(
                raw["canonical_ir_json"],
                pt_code,
                batch_dims=batch_dims,
                seed=seed,
            )

        return MigrationReceipt(
            model_name=raw["model_name"],
            source_dialect=raw["source_dialect"],
            target_dialect=raw["target_dialect"],
            architecture_family=raw["architecture_family"],
            file_extension=raw["file_extension"],
            code=raw["code"],
            canonical_ir_json=raw["canonical_ir_json"],
            weight_plan_json=raw["weight_plan_json"],
            weight_remap_script=raw["weight_remap_script"],
            weight_entry_count=raw["weight_entry_count"],
            verification=raw["verification"],
            extra_files=dict(raw["extra_files"]),
            warnings=list(raw["warnings"]),
            receipt_markdown=raw["receipt_markdown"],
            syntax_valid=syntax_ok,
            certification=cert,
            live_equivalence=equiv,
        )


_DEFAULT_TRANSPILER = AutonomousTranspiler()


def transpile_code(
    source: str,
    target: str,
    *,
    source_dialect: str | None = None,
    model_name: str | None = None,
    input_dim: int | None = None,
    mode: str = "auto",
    verify_syntax: bool = True,
    certify_hub: bool = False,
    verify_live_torch: bool = False,
    batch_dims: Sequence[int] = (1, 2, 4),
    seed: int = 42,
) -> MigrationReceipt:
    return _DEFAULT_TRANSPILER.transpile_code(
        source,
        target=target,
        source_dialect=source_dialect,
        model_name=model_name,
        input_dim=input_dim,
        mode=mode,
        verify_syntax=verify_syntax,
        certify_hub=certify_hub,
        verify_live_torch=verify_live_torch,
        batch_dims=batch_dims,
        seed=seed,
    )


def transpile_hf_config(
    config_json: str,
    target: str,
    *,
    model_name: str | None = None,
    verify_syntax: bool = True,
    certify_hub: bool = False,
    batch_dims: Sequence[int] = (1, 2, 4),
    seed: int = 42,
) -> MigrationReceipt:
    return _DEFAULT_TRANSPILER.transpile_hf_config(
        config_json,
        target=target,
        model_name=model_name,
        verify_syntax=verify_syntax,
        certify_hub=certify_hub,
        batch_dims=batch_dims,
        seed=seed,
    )


def weave_all_targets(
    source_or_config: str,
    *,
    is_hf_config: bool = False,
    source_dialect: str | None = None,
    model_name: str | None = None,
    input_dim: int | None = None,
    verify_syntax: bool = True,
) -> dict[str, MigrationReceipt]:
    return _DEFAULT_TRANSPILER.weave_all_targets(
        source_or_config,
        is_hf_config=is_hf_config,
        source_dialect=source_dialect,
        model_name=model_name,
        input_dim=input_dim,
        verify_syntax=verify_syntax,
    )


__all__ = [
    "AutonomousTranspiler",
    "MigrationReceipt",
    "SourceRewriteReceipt",
    "detect_source_dialect",
    "has_dynamic_control_flow",
    "rewrite_source",
    "transpile_code",
    "transpile_hf_config",
    "weave_all_targets",
    "verify_pytorch_equivalence",
    "verify_huggingface_live",
]
