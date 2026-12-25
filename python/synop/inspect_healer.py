"""Surgical numeric anomaly detection & weight healing (`audit_model`, `heal_model`, `heal_tensor`).

Detects NaN/Inf, dead neurons (zero-norm rows), exploding entries & spectral norms, and collapsed
duplicate rows across any `synop.nn.Module`, then surgically repairs only the offending weights
while leaving healthy parameters untouched.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, List, Optional, Tuple
import numpy as np

from synop.ops._common import _from_np, _tensor_device, _to_np, strict_finite


@dataclass
class NumericHealthConfig:
    dead_row_eps: float = 1e-7
    max_abs_threshold: float = 100.0
    max_spectral_norm: float = 10.0
    collapse_cos_threshold: float = 0.9995
    perturb_scale: float = 0.05
    spectral_power_iters: int = 8
    seed: int = 42


@dataclass
class TensorHealthAudit:
    name: str
    shape: Tuple[int, ...]
    numel: int
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    dead_rows: List[int]
    exploding_count: int
    collapsed_rows: List[int]
    estimated_spectral_norm: float
    max_abs_finite: float
    is_healthy: bool

    @property
    def non_finite_count(self) -> int:
        return self.nan_count + self.pos_inf_count + self.neg_inf_count


@dataclass
class HealReceipt:
    name: str
    strategy: str
    healed_non_finite: int
    reinitialized_dead_rows: int
    clamped_exploding: int
    perturbed_collapsed_rows: int
    spectral_scale_applied: float
    pre_max_abs: float
    post_max_abs: float
    post_all_finite: bool


@dataclass
class ModelHealthReport:
    audits: List[TensorHealthAudit] = field(default_factory=list)
    activation_non_finite: int = 0

    @property
    def is_healthy(self) -> bool:
        return self.activation_non_finite == 0 and all(a.is_healthy for a in self.audits)

    @property
    def anomalous_parameters(self) -> List[TensorHealthAudit]:
        return [a for a in self.audits if not a.is_healthy]

    @property
    def total_non_finite(self) -> int:
        return sum(a.non_finite_count for a in self.audits) + self.activation_non_finite


@dataclass
class ModelHealReport:
    strategy: str
    pre_report: ModelHealthReport
    post_report: ModelHealthReport
    receipts: List[HealReceipt] = field(default_factory=list)

    @property
    def healed_parameter_count(self) -> int:
        return len(self.receipts)

    @property
    def fully_recovered(self) -> bool:
        return self.post_report.is_healthy


def _matrix_2d(arr: np.ndarray) -> Tuple[np.ndarray, int, int]:
    if arr.ndim >= 2:
        rows = arr.shape[0]
        cols = int(np.prod(arr.shape[1:]))
        return arr.reshape(rows, cols), rows, cols
    return arr.reshape(1, arr.size), 1, arr.size


def _spectral_norm(mat: np.ndarray, iters: int = 8) -> float:
    rows, cols = mat.shape
    if rows == 0 or cols == 0:
        return 0.0
    clean = np.where(np.isfinite(mat), mat, 0.0)
    if rows == 1:
        return float(np.linalg.norm(clean))
    u = np.full((rows,), 1.0 / math.sqrt(rows), dtype=np.float64)
    sigma = 0.0
    for _ in range(max(1, iters)):
        v = clean.T @ u
        vn = float(np.linalg.norm(v))
        if vn <= 1e-12:
            return 0.0
        v /= vn
        u = clean @ v
        sigma = float(np.linalg.norm(u))
        if sigma <= 1e-12:
            return 0.0
        u /= sigma
    return float(sigma)


def audit_tensor(
    tensor: Any,
    name: str = "tensor",
    config: Optional[NumericHealthConfig] = None,
) -> TensorHealthAudit:
    cfg = config if config is not None else NumericHealthConfig()
    arr = _to_np(tensor, dtype=np.float64)
    nan_c = int(np.count_nonzero(np.isnan(arr)))
    pos_inf_c = int(np.count_nonzero(np.isposinf(arr)))
    neg_inf_c = int(np.count_nonzero(np.isneginf(arr)))
    finite_mask = np.isfinite(arr)
    finite_abs = np.abs(arr[finite_mask]) if np.any(finite_mask) else np.array([0.0])
    max_abs = float(np.max(finite_abs)) if finite_abs.size else 0.0
    exploding_c = int(np.count_nonzero(finite_abs > cfg.max_abs_threshold))

    mat, rows, cols = _matrix_2d(arr)
    dead_rows: List[int] = []
    collapsed_rows: List[int] = []
    if rows >= 2 and cols >= 2:
        clean_mat = np.where(np.isfinite(mat), mat, 0.0)
        row_norms = np.linalg.norm(clean_mat, axis=1)
        dead_rows = [int(r) for r in np.where(row_norms < cfg.dead_row_eps)[0]]
        if rows <= 256:
            alive = row_norms >= cfg.dead_row_eps
            unit = np.zeros_like(clean_mat)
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

    spec = _spectral_norm(mat, cfg.spectral_power_iters)
    spectral_bad = rows >= 2 and spec > cfg.max_spectral_norm
    is_healthy = (
        nan_c == 0
        and pos_inf_c == 0
        and neg_inf_c == 0
        and exploding_c == 0
        and not dead_rows
        and not collapsed_rows
        and not spectral_bad
    )
    return TensorHealthAudit(
        name=name,
        shape=tuple(int(s) for s in arr.shape),
        numel=int(arr.size),
        nan_count=nan_c,
        pos_inf_count=pos_inf_c,
        neg_inf_count=neg_inf_c,
        dead_rows=dead_rows,
        exploding_count=exploding_c,
        collapsed_rows=collapsed_rows,
        estimated_spectral_norm=spec,
        max_abs_finite=max_abs,
        is_healthy=is_healthy,
    )


def heal_tensor(
    tensor: Any,
    strategy: str = "auto",
    config: Optional[NumericHealthConfig] = None,
    name: str = "tensor",
) -> Tuple[Any, HealReceipt]:
    """Surgically heals anomalous entries/rows/spectral-norm of `tensor` and returns `(healed_tensor, receipt)`."""
    cfg = config if config is not None else NumericHealthConfig()
    audit = audit_tensor(tensor, name=name, config=cfg)
    orig = _to_np(tensor)
    out_dtype = orig.dtype if np.issubdtype(orig.dtype, np.floating) else np.float32
    arr = orig.astype(np.float64, copy=True)
    mat, rows, cols = _matrix_2d(arr)
    rng = np.random.default_rng(cfg.seed ^ (hash(name) & 0xFFFFFFFF))

    kaiming_std = float(np.clip(math.sqrt(2.0 / max(cols, 1)), 1e-3, 1.0))
    healthy_mask = np.isfinite(arr) & (np.abs(arr) <= cfg.max_abs_threshold)
    if int(np.count_nonzero(healthy_mask)) >= 2:
        h_vals = arr[healthy_mask]
        h_mean = float(np.mean(h_vals))
        h_std = float(np.clip(np.std(h_vals), 1e-4, cfg.max_abs_threshold * 0.25))
    else:
        h_mean, h_std = 0.0, kaiming_std

    healed_nf = 0
    reinit_dead = 0
    clamped_exp = 0
    perturbed_col = 0
    spec_scale = 1.0

    # 1. Non-finite sanitization + dead row Kaiming reinit
    if strategy in ("auto", "reinit", "zero_nan"):
        nf_mask = ~np.isfinite(arr)
        healed_nf = int(np.count_nonzero(nf_mask))
        if healed_nf > 0:
            if strategy == "zero_nan":
                arr[nf_mask] = 0.0
            else:
                arr[nf_mask] = rng.normal(h_mean, h_std, size=healed_nf)
        if strategy in ("auto", "reinit") and rows >= 2 and cols >= 2 and audit.dead_rows:
            m2 = arr.reshape(rows, cols)
            for r in audit.dead_rows:
                m2[r, :] = rng.normal(0.0, kaiming_std, size=cols)
                reinit_dead += 1

    # 2. Exploding clamp + collapsed row symmetry-breaking perturbation
    if strategy in ("auto", "perturb"):
        nf_mask = ~np.isfinite(arr)
        if np.any(nf_mask):
            c = int(np.count_nonzero(nf_mask))
            arr[nf_mask] = rng.normal(h_mean, h_std, size=c)
            healed_nf += c
        exp_mask = np.abs(arr) > cfg.max_abs_threshold
        clamped_exp = int(np.count_nonzero(exp_mask))
        if clamped_exp > 0:
            arr = np.clip(arr, -cfg.max_abs_threshold, cfg.max_abs_threshold)
        if rows >= 2 and cols >= 2 and audit.collapsed_rows:
            m2 = arr.reshape(rows, cols)
            for r in audit.collapsed_rows:
                row_v = m2[r, :]
                r_norm = float(np.linalg.norm(row_v))
                delta = rng.normal(0.0, 1.0, size=cols)
                if r_norm > 1e-12:
                    # Gram-Schmidt orthogonal projection guarantees strict cosine decorrelation
                    delta = delta - (float(np.dot(delta, row_v)) / (r_norm * r_norm)) * row_v
                d_norm = float(np.linalg.norm(delta))
                step = max(cfg.perturb_scale, 0.1) * max(r_norm, h_std, 0.1)
                if d_norm > 1e-12:
                    m2[r, :] = row_v + step * (delta / d_norm)
                else:
                    m2[r, 0] += step
                perturbed_col += 1

    # 3. Direction-preserving spectral norm clamp
    if strategy in ("auto", "spectral_clamp") and rows >= 2:
        nf_mask = ~np.isfinite(arr)
        if np.any(nf_mask):
            c = int(np.count_nonzero(nf_mask))
            arr[nf_mask] = rng.normal(h_mean, h_std, size=c)
            healed_nf += c
        sigma = _spectral_norm(arr.reshape(rows, cols), cfg.spectral_power_iters)
        if sigma > cfg.max_spectral_norm and math.isfinite(sigma):
            spec_scale = cfg.max_spectral_norm / sigma
            arr *= spec_scale

    post_all_finite = bool(np.all(np.isfinite(arr)))
    post_max_abs = float(np.max(np.abs(arr))) if arr.size and post_all_finite else float("inf")
    healed = _from_np(arr.astype(out_dtype, copy=False), device=_tensor_device(tensor))
    receipt = HealReceipt(
        name=name,
        strategy=strategy,
        healed_non_finite=healed_nf,
        reinitialized_dead_rows=reinit_dead,
        clamped_exploding=clamped_exp,
        perturbed_collapsed_rows=perturbed_col,
        spectral_scale_applied=spec_scale,
        pre_max_abs=audit.max_abs_finite,
        post_max_abs=post_max_abs,
        post_all_finite=post_all_finite,
    )
    return healed, receipt


def audit_model(
    model: Any,
    sample_input: Any = None,
    config: Optional[NumericHealthConfig] = None,
) -> ModelHealthReport:
    """Audits every parameter, buffer, and optional forward activation of `model` for numeric anomalies."""
    cfg = config if config is not None else NumericHealthConfig()
    audits: List[TensorHealthAudit] = []
    for name, param in model.named_parameters():
        audits.append(audit_tensor(param.data, name=name, config=cfg))
    if hasattr(model, "named_buffers"):
        for name, buf in model.named_buffers():
            audits.append(audit_tensor(buf, name=f"buffer:{name}", config=cfg))

    act_nf = 0
    if sample_input is not None:
        was_training = bool(getattr(model, "training", False))
        if hasattr(model, "eval"):
            model.eval()
        try:
            with strict_finite(False):
                # Trace every intermediate layer output on Sequential models so ReLU/clamp cannot mask hidden NaNs
                if type(model).__name__ == "Sequential" and hasattr(model, "children"):
                    cur = sample_input
                    for layer in model.children():
                        cur = layer(cur)
                        arr = _to_np(cur)
                        if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
                            act_nf += int(arr.size - np.count_nonzero(np.isfinite(arr)))
                else:
                    out = model(sample_input)
                    arr = _to_np(out)
                    if np.issubdtype(arr.dtype, np.floating) or np.issubdtype(arr.dtype, np.complexfloating):
                        act_nf += int(arr.size - np.count_nonzero(np.isfinite(arr)))
        finally:
            if hasattr(model, "train"):
                model.train(was_training)

    return ModelHealthReport(audits=audits, activation_non_finite=act_nf)


def heal_model(
    model: Any,
    strategy: str = "auto",
    config: Optional[NumericHealthConfig] = None,
    only_anomalous: bool = True,
    sample_input: Any = None,
) -> ModelHealReport:
    """Detects anomalous parameters in `model` and surgically repairs their weights in-place."""
    cfg = config if config is not None else NumericHealthConfig()
    pre = audit_model(model, sample_input=sample_input, config=cfg)
    audit_map = {a.name: a for a in pre.audits}
    receipts: List[HealReceipt] = []

    for name, param in model.named_parameters():
        a = audit_map.get(name)
        if only_anomalous and a is not None and a.is_healthy:
            continue
        healed_t, receipt = heal_tensor(param.data, strategy=strategy, config=cfg, name=name)
        param.set_data(healed_t)
        receipts.append(receipt)

    post = audit_model(model, sample_input=sample_input, config=cfg)
    return ModelHealReport(strategy=strategy, pre_report=pre, post_report=post, receipts=receipts)


__all__ = [
    "NumericHealthConfig",
    "TensorHealthAudit",
    "HealReceipt",
    "ModelHealthReport",
    "ModelHealReport",
    "audit_tensor",
    "audit_model",
    "heal_tensor",
    "heal_model",
]
