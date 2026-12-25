"""Precision numeric auditing (`audit_model`, `audit_activations`, `audit_grads`) and
explicit, deterministic weight editing (`WeightEditor`, `snapshot_weights`, `restore_weights`,
`patch_weights`, `reinit_rows`, `rescale_spectral`, `project_out_direction`, `rank1_update`, `blend_weights`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
from synop.l3_tensor_math import _nd as _syn

from synop.l3_tensor_math import analysis as _sanalysis, linalg as _slinalg
from synop._core import Tensor, inspect as _rinspect
from synop.l3_tensor_math.ops._common import _from_np, _tensor_device, _to_np, strict_finite


def _l2_norm(arr: _syn.ndarray) -> float:
    flat = _syn.asarray(arr, dtype=_syn.float64).reshape(-1)
    if flat.size == 0:
        return 0.0
    return float(_sanalysis.vector_norm(flat.tolist(), "l2"))


@dataclass
class WeightAuditConfig:
    dead_row_eps: float = 1e-7
    max_abs_threshold: float = 100.0
    max_spectral_norm: float = 10.0
    collapse_cos_threshold: float = 0.9995
    dead_act_zero_ratio: float = 0.99
    saturation_abs_threshold: float = 1e4
    vanishing_grad_norm: float = 1e-8
    exploding_grad_ratio: float = 10.0
    spectral_power_iters: int = 10
    max_reported_indices: int = 64


@dataclass
class TensorAuditReport:
    name: str
    shape: Tuple[int, ...]
    numel: int
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    nan_indices: List[int]
    inf_indices: List[int]
    dead_rows: List[int]
    exploding_count: int
    exploding_indices: List[int]
    collapsed_rows: List[int]
    estimated_spectral_norm: float
    effective_rank: float
    condition_number: float
    max_abs_finite: float
    is_clean: bool

    @property
    def non_finite_count(self) -> int:
        return self.nan_count + self.pos_inf_count + self.neg_inf_count


@dataclass
class ActivationAudit:
    layer_name: str
    shape: Tuple[int, ...]
    non_finite_count: int
    zero_ratio: float
    max_abs_finite: float
    variance: float
    is_dead: bool
    is_saturated: bool
    is_clean: bool


@dataclass
class GradParamAudit:
    name: str
    has_grad: bool
    non_finite_count: int
    grad_norm: float
    weight_norm: float
    grad_to_weight_ratio: float
    is_vanishing: bool
    is_exploding: bool
    is_clean: bool


@dataclass
class GradAuditReport:
    audits: List[GradParamAudit] = field(default_factory=list)

    @property
    def is_clean(self) -> bool:
        return all(a.is_clean for a in self.audits)

    @property
    def anomalous_grads(self) -> List[GradParamAudit]:
        return [a for a in self.audits if not a.is_clean]


@dataclass
class ModelAuditReport:
    param_audits: List[TensorAuditReport] = field(default_factory=list)
    activation_audits: List[ActivationAudit] = field(default_factory=list)
    grad_report: Optional[GradAuditReport] = None

    @property
    def is_clean(self) -> bool:
        ok_p = all(a.is_clean for a in self.param_audits)
        ok_a = all(a.is_clean for a in self.activation_audits)
        ok_g = True if self.grad_report is None else self.grad_report.is_clean
        return ok_p and ok_a and ok_g

    @property
    def anomalous_parameters(self) -> List[TensorAuditReport]:
        return [a for a in self.param_audits if not a.is_clean]

    @property
    def anomalous_activations(self) -> List[ActivationAudit]:
        return [a for a in self.activation_audits if not a.is_clean]


@dataclass
class WeightEditReceipt:
    name: str
    operation: str
    modified_elements: int
    pre_max_abs: float
    post_max_abs: float
    max_delta: float
    post_all_finite: bool


# ---------------------------------------------------------------------------
# 1. Precision Detection Tools (`audit_tensor`, `audit_activations`, `audit_grads`, `audit_model`)
# ---------------------------------------------------------------------------


def _matrix_2d(arr: _syn.ndarray) -> Tuple[_syn.ndarray, int, int]:
    if arr.ndim >= 2:
        rows = arr.shape[0]
        cols = int(_syn.prod(arr.shape[1:]))
        return arr.reshape(rows, cols), rows, cols
    return arr.reshape(1, arr.size), 1, arr.size


def _spectral_and_rank(mat: _syn.ndarray) -> Tuple[float, float, float]:
    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        return 0.0, 0.0, 0.0
    clean = _syn.where(_syn.isfinite(mat), mat, 0.0)
    if rows == 1 or cols == 1:
        nrm = _l2_norm(clean)
        return nrm, 1.0 if nrm > 0 else 0.0, 1.0 if nrm > 0 else float("inf")
    if min(rows, cols) <= 256:
        _, s_t, _ = _slinalg.svd(_from_np(clean.astype(_syn.float32)), full_matrices=False)
        s = _to_np(s_t, dtype=_syn.float64).reshape(-1)
        smax = float(s[0]) if s.size else 0.0
        smin = float(s[-1]) if s.size else 0.0
        cond = (smax / smin) if smin > 1e-12 else (float("inf") if smax > 0 else 0.0)
        s_pos = s[s > 1e-12]
        if s_pos.size:
            p = s_pos / _syn.sum(s_pos)
            eff_rank = float(math.exp(-float(_syn.sum(p * _syn.log(p)))))
        else:
            eff_rank = 0.0
        return smax, eff_rank, cond
    # Fast power iteration for very wide matrices backed by synop.analysis.vector_norm
    u = _syn.full((rows,), 1.0 / math.sqrt(rows), dtype=_syn.float64)
    sigma = 0.0
    for _ in range(10):
        v = clean.T @ u
        vn = _l2_norm(v)
        if vn <= 1e-12:
            return 0.0, 0.0, 0.0
        v /= vn
        u = clean @ v
        sigma = _l2_norm(u)
        if sigma <= 1e-12:
            return 0.0, 0.0, 0.0
        u /= sigma
    frob_sq = float(_syn.sum(clean * clean))
    stable_rank = frob_sq / max(sigma * sigma, 1e-12)
    return sigma, stable_rank, float("nan")


def audit_tensor(
    tensor: Any,
    name: str = "tensor",
    config: Optional[WeightAuditConfig] = None,
) -> TensorAuditReport:
    cfg = config if config is not None else WeightAuditConfig()
    arr = _to_np(tensor, dtype=_syn.float64)
    mat, rows, cols = _matrix_2d(arr)
    spec, eff_rank, cond = _spectral_and_rank(mat)

    if isinstance(tensor, Tensor) and hasattr(_rinspect, "audit_weight_tensor"):
        rd = _rinspect.audit_weight_tensor(
            tensor,
            name,
            float(cfg.dead_row_eps),
            float(cfg.max_abs_threshold),
            float(cfg.max_spectral_norm),
            float(cfg.collapse_cos_threshold),
            int(cfg.spectral_power_iters),
            int(cfg.max_reported_indices),
        )
        rust_spec = float(rd["estimated_spectral_norm"])
        final_spec = spec if min(rows, cols) <= 256 else rust_spec
        spectral_bad = rows >= 2 and final_spec > cfg.max_spectral_norm
        is_clean = (
            int(rd["nan_count"]) == 0
            and int(rd["pos_inf_count"]) == 0
            and int(rd["neg_inf_count"]) == 0
            and int(rd["exploding_count"]) == 0
            and not rd["dead_rows"]
            and not rd["collapsed_rows"]
            and not spectral_bad
        )
        return TensorAuditReport(
            name=str(rd["name"]),
            shape=tuple(int(s) for s in rd["shape"]),
            numel=int(rd["numel"]),
            nan_count=int(rd["nan_count"]),
            pos_inf_count=int(rd["pos_inf_count"]),
            neg_inf_count=int(rd["neg_inf_count"]),
            nan_indices=[int(i) for i in rd["nan_indices"]],
            inf_indices=[int(i) for i in rd["inf_indices"]],
            dead_rows=[int(r) for r in rd["dead_rows"]],
            exploding_count=int(rd["exploding_count"]),
            exploding_indices=[int(i) for i in rd["exploding_indices"]],
            collapsed_rows=[int(r) for r in rd["collapsed_rows"]],
            estimated_spectral_norm=final_spec,
            effective_rank=eff_rank,
            condition_number=cond,
            max_abs_finite=float(rd["max_abs_finite"]),
            is_clean=is_clean,
        )

    flat = arr.reshape(-1)
    nan_idx = _syn.flatnonzero(_syn.isnan(flat))
    pos_inf_idx = _syn.flatnonzero(_syn.isposinf(flat))
    neg_inf_idx = _syn.flatnonzero(_syn.isneginf(flat))
    inf_idx = _syn.sort(_syn.concatenate([pos_inf_idx, neg_inf_idx]))

    finite_mask = _syn.isfinite(flat)
    finite_vals = _syn.abs(flat[finite_mask])
    max_abs = float(_syn.max(finite_vals)) if finite_vals.size else 0.0
    exp_idx = _syn.flatnonzero(finite_mask & (_syn.abs(flat) > cfg.max_abs_threshold))

    dead_rows: List[int] = []
    collapsed_rows: List[int] = []
    if rows >= 2 and cols >= 2:
        clean_mat = _syn.where(_syn.isfinite(mat), mat, 0.0)
        row_norms = _syn.array([_l2_norm(clean_mat[r]) for r in range(rows)], dtype=_syn.float64)
        dead_rows = [int(r) for r in _syn.flatnonzero(row_norms < cfg.dead_row_eps)]
        if rows <= 256:
            alive = row_norms >= cfg.dead_row_eps
            unit = _syn.zeros_like(clean_mat)
            unit[alive] = clean_mat[alive] / row_norms[alive, None]
            cos_mat = unit @ unit.T
            marked = set()
            for i in range(rows):
                if not alive[i] or i in marked:
                    continue
                for j in range(i + 1, rows):
                    if alive[j] and j not in marked and cos_mat[i, j] > cfg.collapse_cos_threshold:
                        marked.add(j)
                        collapsed_rows.append(j)

    spectral_bad = rows >= 2 and spec > cfg.max_spectral_norm
    is_clean = (
        nan_idx.size == 0
        and inf_idx.size == 0
        and exp_idx.size == 0
        and not dead_rows
        and not collapsed_rows
        and not spectral_bad
    )
    cap = cfg.max_reported_indices
    return TensorAuditReport(
        name=name,
        shape=tuple(int(s) for s in arr.shape),
        numel=int(flat.size),
        nan_count=int(nan_idx.size),
        pos_inf_count=int(pos_inf_idx.size),
        neg_inf_count=int(neg_inf_idx.size),
        nan_indices=[int(i) for i in nan_idx[:cap]],
        inf_indices=[int(i) for i in inf_idx[:cap]],
        dead_rows=dead_rows,
        exploding_count=int(exp_idx.size),
        exploding_indices=[int(i) for i in exp_idx[:cap]],
        collapsed_rows=collapsed_rows,
        estimated_spectral_norm=spec,
        effective_rank=eff_rank,
        condition_number=cond,
        max_abs_finite=max_abs,
        is_clean=is_clean,
    )


def audit_activations(
    model: Any,
    sample_input: Any,
    config: Optional[WeightAuditConfig] = None,
) -> List[ActivationAudit]:
    """Instruments every submodule of an arbitrary nested `nn.Module` to inspect intermediate outputs."""
    cfg = config if config is not None else WeightAuditConfig()
    records: List[ActivationAudit] = []
    originals: List[Tuple[Any, Any]] = []

    def _inspect_output(layer_name: str, out: Any) -> None:
        if isinstance(out, (tuple, list)):
            for idx, item in enumerate(out):
                _inspect_output(f"{layer_name}[{idx}]", item)
            return
        try:
            arr = _to_np(out, dtype=_syn.float64)
        except Exception:
            return
        if not (_syn.issubdtype(arr.dtype, _syn.floating) or _syn.issubdtype(arr.dtype, _syn.complexfloating)):
            return
        nf = int(arr.size - _syn.count_nonzero(_syn.isfinite(arr)))
        finite = arr[_syn.isfinite(arr)]
        zero_ratio = float(_syn.mean(finite == 0.0)) if finite.size else 1.0
        max_abs = float(_syn.max(_syn.abs(finite))) if finite.size else 0.0
        var = float(_syn.var(finite)) if finite.size else 0.0
        is_dead = arr.size > 1 and zero_ratio >= cfg.dead_act_zero_ratio
        is_sat = max_abs > cfg.saturation_abs_threshold
        records.append(
            ActivationAudit(
                layer_name=layer_name or "<root>",
                shape=tuple(int(s) for s in arr.shape),
                non_finite_count=nf,
                zero_ratio=zero_ratio,
                max_abs_finite=max_abs,
                variance=var,
                is_dead=is_dead,
                is_saturated=is_sat,
                is_clean=(nf == 0 and not is_dead and not is_sat),
            )
        )

    named = model.named_modules() if hasattr(model, "named_modules") else [("", model)]
    for name, mod in named:
        orig_fwd = mod.forward

        def _make_wrapped(orig_fn, lname):
            def _wrapped(*args, **kwargs):
                res = orig_fn(*args, **kwargs)
                _inspect_output(lname, res)
                return res
            return _wrapped

        originals.append((mod, orig_fwd))
        object.__setattr__(mod, "forward", _make_wrapped(orig_fwd, name))

    was_training = bool(getattr(model, "training", False))
    if hasattr(model, "eval"):
        model.eval()
    try:
        with strict_finite(False):
            _ = model(sample_input)
    finally:
        for mod, orig_fwd in originals:
            object.__setattr__(mod, "forward", orig_fwd)
        if hasattr(model, "train"):
            model.train(was_training)

    return records


def audit_grads(
    model: Any,
    config: Optional[WeightAuditConfig] = None,
) -> GradAuditReport:
    """Audits every parameter's `.grad` after backward for NaN/Inf, vanishing, or exploding ratios."""
    cfg = config if config is not None else WeightAuditConfig()
    audits: List[GradParamAudit] = []
    for name, param in model.named_parameters():
        w_arr = _to_np(param.data, dtype=_syn.float64)
        w_norm = _l2_norm(_syn.where(_syn.isfinite(w_arr), w_arr, 0.0))
        g = getattr(param, "grad", None)
        if g is None:
            audits.append(
                GradParamAudit(
                    name=name,
                    has_grad=False,
                    non_finite_count=0,
                    grad_norm=0.0,
                    weight_norm=w_norm,
                    grad_to_weight_ratio=0.0,
                    is_vanishing=False,
                    is_exploding=False,
                    is_clean=True,
                )
            )
            continue
        g_arr = _to_np(g, dtype=_syn.float64)
        nf = int(g_arr.size - _syn.count_nonzero(_syn.isfinite(g_arr)))
        g_norm = _l2_norm(_syn.where(_syn.isfinite(g_arr), g_arr, 0.0))
        ratio = (g_norm / w_norm) if w_norm > 1e-4 else 0.0
        vanish = g_norm < cfg.vanishing_grad_norm
        explode = (w_norm > 1e-4 and ratio > cfg.exploding_grad_ratio) or (g_norm > cfg.max_abs_threshold)
        audits.append(
            GradParamAudit(
                name=name,
                has_grad=True,
                non_finite_count=nf,
                grad_norm=g_norm,
                weight_norm=w_norm,
                grad_to_weight_ratio=ratio,
                is_vanishing=vanish,
                is_exploding=explode,
                is_clean=(nf == 0 and not vanish and not explode),
            )
        )
    return GradAuditReport(audits=audits)


def audit_model(
    model: Any,
    sample_input: Any = None,
    include_grads: bool = False,
    config: Optional[WeightAuditConfig] = None,
) -> ModelAuditReport:
    """Full forensic audit of parameters, buffers, intermediate activations, and gradients."""
    cfg = config if config is not None else WeightAuditConfig()
    p_audits: List[TensorAuditReport] = []
    for name, param in model.named_parameters():
        p_audits.append(audit_tensor(param.data, name=name, config=cfg))
    if hasattr(model, "named_buffers"):
        for name, buf in model.named_buffers():
            p_audits.append(audit_tensor(buf, name=f"buffer:{name}", config=cfg))
    a_audits = audit_activations(model, sample_input, config=cfg) if sample_input is not None else []
    g_rep = audit_grads(model, config=cfg) if include_grads else None
    return ModelAuditReport(param_audits=p_audits, activation_audits=a_audits, grad_report=g_rep)


# ---------------------------------------------------------------------------
# 2. Explicit, Deterministic Weight Editing Tools
# ---------------------------------------------------------------------------


def _get_param(model: Any, param_name: str) -> Any:
    pmap = dict(model.named_parameters())
    if param_name not in pmap:
        raise KeyError(f"Parameter '{param_name}' not found. Available: {sorted(pmap.keys())}")
    return pmap[param_name]


def _commit_param(param: Any, name: str, op: str, before: _syn.ndarray, after: _syn.ndarray, modified: int) -> WeightEditReceipt:
    pre_fin = _syn.abs(before[_syn.isfinite(before)])
    pre_max = float(_syn.max(pre_fin)) if pre_fin.size else 0.0
    post_all_finite = bool(_syn.all(_syn.isfinite(after)))
    post_max = float(_syn.max(_syn.abs(after))) if after.size and post_all_finite else float("inf")
    both_fin = _syn.isfinite(before) & _syn.isfinite(after)
    max_delta = float(_syn.max(_syn.abs(after[both_fin] - before[both_fin]))) if _syn.any(both_fin) else 0.0
    orig_dtype = before.dtype if _syn.issubdtype(before.dtype, _syn.floating) else _syn.float32
    param.set_data(_from_np(after.astype(orig_dtype, copy=False), device=_tensor_device(param.data)))
    return WeightEditReceipt(
        name=name,
        operation=op,
        modified_elements=int(modified),
        pre_max_abs=pre_max,
        post_max_abs=post_max,
        max_delta=max_delta,
        post_all_finite=post_all_finite,
    )


def snapshot_weights(model: Any) -> Dict[str, Tuple[_syn.ndarray, str]]:
    """Captures a lightweight CPU snapshot of all parameters for deterministic rollback."""
    return {
        name: (_to_np(p.data).copy(), _tensor_device(p.data))
        for name, p in model.named_parameters()
    }


def restore_weights(model: Any, snapshot: Dict[str, Tuple[_syn.ndarray, str]]) -> None:
    """Restores all parameters bit-exactly from a snapshot created by `snapshot_weights`."""
    pmap = dict(model.named_parameters())
    for name, (arr, dev) in snapshot.items():
        if name in pmap:
            pmap[name].set_data(_from_np(arr.copy(), device=dev))


def patch_weights(
    model: Any,
    param_name: str,
    indices_or_mask: Any,
    values: Any,
) -> WeightEditReceipt:
    """Explicitly updates elements selected by flat indices, coordinate tuple, or boolean mask (Rust fast path)."""
    param = _get_param(model, param_name)
    if (
        isinstance(param.data, Tensor)
        and not isinstance(indices_or_mask, tuple)
        and not (isinstance(indices_or_mask, _syn.ndarray) and indices_or_mask.dtype == _syn.bool_)
        and hasattr(_rinspect, "edit_patch_indices")
    ):
        idx_list = [int(i) for i in _syn.asarray(indices_or_mask, dtype=_syn.int64).reshape(-1)]
        val_arr = _syn.asarray(values, dtype=_syn.float32)
        val_list = [float(val_arr)] * len(idx_list) if val_arr.ndim == 0 else [float(v) for v in val_arr.reshape(-1)]
        new_t, rd = _rinspect.edit_patch_indices(param.data, param_name, idx_list, val_list)
        param.set_data(new_t)
        return WeightEditReceipt(**rd)
    before = _to_np(param.data)
    after = before.astype(_syn.float64, copy=True)
    if isinstance(indices_or_mask, _syn.ndarray) and indices_or_mask.dtype == _syn.bool_:
        modified = int(_syn.count_nonzero(indices_or_mask))
        after[indices_or_mask] = values
    elif isinstance(indices_or_mask, tuple):
        before_sel = after[indices_or_mask]
        modified = int(_syn.size(before_sel))
        after[indices_or_mask] = values
    else:
        idx = _syn.asarray(indices_or_mask, dtype=_syn.int64).reshape(-1)
        flat = after.reshape(-1)
        flat[idx] = _syn.asarray(values, dtype=_syn.float64) if _syn.ndim(values) > 0 else float(values)
        modified = int(idx.size)
    return _commit_param(param, param_name, "patch_weights", before, after, modified)


def reinit_rows(
    model: Any,
    param_name: str,
    rows: Sequence[int],
    method: str = "kaiming",
    seed: int = 42,
) -> WeightEditReceipt:
    """Explicitly reinitializes only the specified rows using `kaiming`, `xavier`, or `orthogonal`."""
    param = _get_param(model, param_name)
    if (
        method in ("kaiming", "xavier")
        and isinstance(param.data, Tensor)
        and hasattr(_rinspect, "edit_reinit_rows")
    ):
        shape = param.data.shape
        n_rows = int(shape[0]) if len(shape) >= 2 else 1
        cols = int(_syn.prod(shape[1:])) if len(shape) >= 2 else int(param.data.numel)
        row_list = [int(r) for r in rows if 0 <= int(r) < n_rows]
        std = math.sqrt(2.0 / max(cols, 1)) if method == "kaiming" else math.sqrt(2.0 / max(n_rows + cols, 1))
        new_t, rd = _rinspect.edit_reinit_rows(param.data, param_name, row_list, float(std), int(seed))
        param.set_data(new_t)
        rd["operation"] = f"reinit_rows({method})"
        return WeightEditReceipt(**rd)
    before = _to_np(param.data)
    after = before.astype(_syn.float64, copy=True)
    mat, n_rows, cols = _matrix_2d(after)
    rng = _syn.random.default_rng(int(seed))
    row_list = [int(r) for r in rows if 0 <= int(r) < n_rows]
    if method == "kaiming":
        std = math.sqrt(2.0 / max(cols, 1))
        for r in row_list:
            mat[r, :] = rng.normal(0.0, std, size=cols)
    elif method == "xavier":
        std = math.sqrt(2.0 / max(n_rows + cols, 1))
        for r in row_list:
            mat[r, :] = rng.normal(0.0, std, size=cols)
    elif method == "orthogonal":
        k = len(row_list)
        if k > 0:
            raw = rng.normal(0.0, 1.0, size=(max(k, cols), cols)).astype(_syn.float32)
            q_t, _ = _slinalg.qr(_from_np(raw), full_matrices=False)
            q = _to_np(q_t, dtype=_syn.float64)
            for idx, r in enumerate(row_list):
                mat[r, :] = q[idx % q.shape[0], :cols]
    else:
        raise ValueError(f"Unsupported reinit method: {method}")
    return _commit_param(param, param_name, f"reinit_rows({method})", before, mat.reshape(before.shape), len(row_list) * cols)


def rescale_spectral(
    model: Any,
    param_name: str,
    max_sigma: float,
) -> WeightEditReceipt:
    """Uniformly scales a 2D+ parameter so its spectral norm is <= `max_sigma` (Rust `synop_inspect::WeightEditor`)."""
    param = _get_param(model, param_name)
    if isinstance(param.data, Tensor) and hasattr(_rinspect, "edit_rescale_spectral"):
        new_t, rd = _rinspect.edit_rescale_spectral(param.data, param_name, float(max_sigma), 10)
        param.set_data(new_t)
        return WeightEditReceipt(**rd)
    before = _to_np(param.data)
    after = before.astype(_syn.float64, copy=True)
    mat, _, _ = _matrix_2d(after)
    sigma, _, _ = _spectral_and_rank(mat)
    modified = 0
    if sigma > float(max_sigma) and math.isfinite(sigma) and max_sigma > 0:
        after *= float(max_sigma) / sigma
        modified = int(after.size)
    return _commit_param(param, param_name, "rescale_spectral", before, after, modified)


def project_out_direction(
    model: Any,
    param_name: str,
    direction: Any,
    axis: str = "input",
) -> WeightEditReceipt:
    """Orthogonally removes unit vector `u` from `W`: `W(I - u u^T)` (`axis='input'`, Rust native) or `(I - u u^T)W`."""
    param = _get_param(model, param_name)
    u = _to_np(direction, dtype=_syn.float64).reshape(-1)
    nrm = _l2_norm(u)
    if nrm <= 1e-12:
        raise ValueError("Direction vector must have non-zero norm")
    if axis == "input" and isinstance(param.data, Tensor) and hasattr(_rinspect, "edit_project_out_direction"):
        cols = int(_syn.prod(param.data.shape[1:])) if len(param.data.shape) >= 2 else int(param.data.numel)
        if u.size != cols:
            raise ValueError(f"Input direction length {u.size} != weight cols {cols}")
        new_t, rd = _rinspect.edit_project_out_direction(param.data, param_name, [float(v) for v in u])
        param.set_data(new_t)
        return WeightEditReceipt(**rd)
    before = _to_np(param.data)
    after = before.astype(_syn.float64, copy=True)
    mat, rows, cols = _matrix_2d(after)
    u = u / nrm
    if axis == "input":
        if u.size != cols:
            raise ValueError(f"Input direction length {u.size} != weight cols {cols}")
        mat = mat - _syn.outer(mat @ u, u)
    elif axis == "output":
        if u.size != rows:
            raise ValueError(f"Output direction length {u.size} != weight rows {rows}")
        mat = mat - _syn.outer(u, u @ mat)
    else:
        raise ValueError(f"axis must be 'input' or 'output', got {axis}")
    return _commit_param(param, param_name, f"project_out_direction({axis})", before, mat.reshape(before.shape), int(after.size))


def rank1_update(
    model: Any,
    param_name: str,
    key: Any,
    target_value: Any,
    preserve_keys: Any = None,
    ridge: float = 1e-6,
) -> WeightEditReceipt:
    """Closed-form minimum-norm (optionally null-space constrained) rank-1 weight update.

    Solves `W' k = target_value` while preserving `W' K_0 = W K_0` when `preserve_keys` (`[M, in_dim]`)
    is provided, by projecting `k` onto the orthogonal complement of `span(K_0)`.
    """
    param = _get_param(model, param_name)
    before = _to_np(param.data)
    after = before.astype(_syn.float64, copy=True)
    mat, rows, cols = _matrix_2d(after)
    k = _to_np(key, dtype=_syn.float64).reshape(-1)
    v_t = _to_np(target_value, dtype=_syn.float64).reshape(-1)
    if k.size != cols or v_t.size != rows:
        raise ValueError(f"Shape mismatch: W={mat.shape}, key={k.shape}, target_value={v_t.shape}")

    residual = v_t - mat @ k
    k_eff = k.copy()
    if preserve_keys is not None:
        k0 = _to_np(preserve_keys, dtype=_syn.float64)
        if k0.ndim == 1:
            k0 = k0[None, :]
        # Orthonormal basis Q of row-space(K_0) via SynOP Rust SVD, then project k onto null(K_0)
        _, s_t, vt_t = _slinalg.svd(_from_np(k0.astype(_syn.float32)), full_matrices=False)
        s = _to_np(s_t, dtype=_syn.float64).reshape(-1)
        vt = _to_np(vt_t, dtype=_syn.float64)
        basis = vt[s > 1e-6]
        if basis.size > 0:
            k_eff = k - basis.T @ (basis @ k)
    denom = float(_syn.dot(k_eff, k))
    if abs(denom) < 1e-10:
        # Ridge-regularized fallback if k lies fully inside span(preserve_keys)
        denom = float(_syn.dot(k_eff, k_eff)) + float(ridge)
    delta = _syn.outer(residual, k_eff) / denom
    mat = mat + delta
    return _commit_param(param, param_name, "rank1_update", before, mat.reshape(before.shape), int(after.size))


def blend_weights(
    model: Any,
    other_state_dict: Dict[str, Any],
    alpha: float = 0.5,
    mode: str = "lerp",
) -> List[WeightEditReceipt]:
    """Blends matching parameters of `model` with `other_state_dict` via `lerp` or spherical `slerp`."""
    t = float(alpha)
    receipts: List[WeightEditReceipt] = []
    for name, param in model.named_parameters():
        if name not in other_state_dict:
            continue
        before = _to_np(param.data)
        a = before.astype(_syn.float64)
        b = _to_np(other_state_dict[name], dtype=_syn.float64).reshape(a.shape)
        if mode == "lerp":
            out = (1.0 - t) * a + t * b
        elif mode == "slerp":
            fa, fb = a.reshape(-1), b.reshape(-1)
            na, nb = _l2_norm(fa), _l2_norm(fb)
            if na <= 1e-12 or nb <= 1e-12:
                out = (1.0 - t) * a + t * b
            else:
                dot = float(_syn.clip(_syn.dot(fa / na, fb / nb), -1.0, 1.0))
                omega = math.acos(dot)
                if abs(omega) < 1e-6:
                    out = (1.0 - t) * a + t * b
                else:
                    so = math.sin(omega)
                    interp_norm = (1.0 - t) * na + t * nb
                    dir_vec = (math.sin((1.0 - t) * omega) / so) * (fa / na) + (math.sin(t * omega) / so) * (fb / nb)
                    out = (dir_vec * interp_norm).reshape(a.shape)
        else:
            raise ValueError(f"Unsupported blend mode: {mode}")
        receipts.append(_commit_param(param, name, f"blend_weights({mode})", before, out, int(before.size)))
    return receipts


class WeightEditor:
    """Scoped deterministic editor with automatic snapshot rollback on exception or failed post-check."""

    def __init__(self, model: Any, *, verify_fn: Optional[Callable[[Any], bool]] = None) -> None:
        self.model = model
        self.verify_fn = verify_fn
        self._snapshot: Optional[Dict[str, Tuple[_syn.ndarray, str]]] = None
        self.receipts: List[WeightEditReceipt] = []
        self.rolled_back: bool = False

    def __enter__(self) -> "WeightEditor":
        self._snapshot = snapshot_weights(self.model)
        self.receipts = []
        self.rolled_back = False
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if exc_type is not None:
            self.rollback()
            return False
        if self.verify_fn is not None and not bool(self.verify_fn(self.model)):
            self.rollback()
        return False

    def rollback(self) -> None:
        if self._snapshot is not None:
            restore_weights(self.model, self._snapshot)
            self.rolled_back = True

    def patch(self, param_name: str, indices_or_mask: Any, values: Any) -> WeightEditReceipt:
        r = patch_weights(self.model, param_name, indices_or_mask, values)
        self.receipts.append(r)
        return r

    def reinit_rows(self, param_name: str, rows: Sequence[int], method: str = "kaiming", seed: int = 42) -> WeightEditReceipt:
        r = reinit_rows(self.model, param_name, rows, method=method, seed=seed)
        self.receipts.append(r)
        return r

    def rescale_spectral(self, param_name: str, max_sigma: float) -> WeightEditReceipt:
        r = rescale_spectral(self.model, param_name, max_sigma)
        self.receipts.append(r)
        return r

    def project_out_direction(self, param_name: str, direction: Any, axis: str = "input") -> WeightEditReceipt:
        r = project_out_direction(self.model, param_name, direction, axis=axis)
        self.receipts.append(r)
        return r

    def rank1_update(self, param_name: str, key: Any, target_value: Any, preserve_keys: Any = None) -> WeightEditReceipt:
        r = rank1_update(self.model, param_name, key, target_value, preserve_keys=preserve_keys)
        self.receipts.append(r)
        return r

    def blend(self, other_state_dict: Dict[str, Any], alpha: float = 0.5, mode: str = "lerp") -> List[WeightEditReceipt]:
        rs = blend_weights(self.model, other_state_dict, alpha=alpha, mode=mode)
        self.receipts.extend(rs)
        return rs


__all__ = [
    "WeightAuditConfig",
    "TensorAuditReport",
    "ActivationAudit",
    "GradParamAudit",
    "GradAuditReport",
    "ModelAuditReport",
    "WeightEditReceipt",
    "audit_tensor",
    "audit_activations",
    "audit_grads",
    "audit_model",
    "snapshot_weights",
    "restore_weights",
    "patch_weights",
    "reinit_rows",
    "rescale_spectral",
    "project_out_direction",
    "rank1_update",
    "blend_weights",
    "WeightEditor",
]
