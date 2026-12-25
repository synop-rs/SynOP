"""SynOP Layer 3b (`synop-inspect`): Spectral/Delta/Grad/Hessian Forensics, SmoothQuant & Reports."""

from __future__ import annotations

from typing import TypedDict

from synop._core import inspect as _inspect


class JacobianSpectrumReport(TypedDict):
    in_dim: int
    out_dim: int
    singular_values: list[float]
    sigma_max: float
    sigma_min: float
    condition_number: float
    frobenius_norm_sq: float
    frobenius_norm: float
    mean_squared_gain_chi1: float
    stable_rank: float
    effective_rank: float
    is_exact: bool


class LayerIsometryRecord(TypedDict):
    layer_index: int
    layer_name: str
    in_dim: int
    out_dim: int
    sigma_max: float
    sigma_min: float
    condition_number: float
    mean_squared_gain_chi1: float
    stable_rank: float
    log_sigma_max: float
    cumulative_log_gain: float


class DynamicalIsometryProfile(TypedDict):
    layers: list[LayerIsometryRecord]
    total_log_gain: float
    worst_vanishing_layer: int | None
    worst_exploding_layer: int | None
    worst_rank_collapse_layer: int | None


class SensitivityMapReport(TypedDict):
    in_dim: int
    out_dim: int
    input_l2_sensitivities: list[float]
    output_l2_sensitivities: list[float]
    top_influential_inputs: list[tuple[int, float]]


class GradientCheckReport(TypedDict):
    method: str
    num_elements: int
    passed: bool
    max_abs_err: float
    max_rel_err: float
    mean_abs_err: float
    worst_index: int
    analytic_at_worst: float
    numeric_at_worst: float
    non_finite_count: int
    numeric_grad: list[float]


class AdjointCheckReport(TypedDict):
    num_probes: int
    passed: bool
    max_abs_err: float
    max_rel_err: float
    worst_probe: int
    jvp_dot_at_worst: float
    vjp_dot_at_worst: float
    non_finite_count: int


class HessianSymmetryReport(TypedDict):
    num_probes: int
    passed: bool
    max_abs_err: float
    max_rel_err: float
    worst_probe: int
    u_h_v_at_worst: float
    v_h_u_at_worst: float


class DeterminismCheckReport(TypedDict):
    trials: int
    bitwise_deterministic: bool
    max_drift: float
    non_finite_count: int
    subnormal_count: int


class TensorNormMetrics(TypedDict):
    numel: int
    l1_norm: float
    l2_norm: float
    linf_norm: float
    rms_norm: float
    crest_factor: float
    zero_fraction: float
    subnormal_fraction: float
    nan_count: int
    pos_inf_count: int
    neg_inf_count: int
    has_non_finite: bool
    non_finite_count: int
    fp8_e4m3_headroom_db: float
    bf16_min_normal_margin: float
    spectral_norm: float | None
    stable_rank: float | None


class LayerNormHealth(TypedDict):
    path_id: int
    layer_name: str
    weight_norms: TensorNormMetrics
    grad_norms: TensorNormMetrics | None
    activation_norms: TensorNormMetrics | None
    update_norms: TensorNormMetrics | None
    update_to_weight_ratio: float | None
    grad_to_weight_ratio: float | None
    grad_norm_z_score: float | None
    clip_saturated: bool


class DiagnosticFinding(TypedDict):
    severity: str
    category: str
    path_id: int
    message: str


class LayerFlowRatio(TypedDict):
    from_layer: str
    to_layer: str
    grad_norm_ratio: float


class NormCheckReport(TypedDict):
    step: int
    layers: list[LayerNormHealth]
    flow_ratios: list[LayerFlowRatio]
    global_param_l2: float
    global_grad_l2: float
    clip_saturation_rate: float
    has_critical: bool
    findings: list[DiagnosticFinding]


QuantSensitivityForensics = _inspect.QuantSensitivityForensics
ActivationDistributionProbe = _inspect.ActivationDistributionProbe
GradConflictAnalyzer = _inspect.GradConflictAnalyzer
GradScaleAndSnrAnalyzer = _inspect.GradScaleAndSnrAnalyzer
OnlineWelfordState = _inspect.OnlineWelfordState
TelemetryCollector = _inspect.TelemetryCollector
InspectReport = _inspect.InspectReport
ProbeWeaveDirective = _inspect.ProbeWeaveDirective
ProbeSessionStream = _inspect.ProbeSessionStream
ProbeSession = _inspect.ProbeSession
ActiveSessionRegistry = _inspect.ActiveSessionRegistry
PluginRegistry = _inspect.PluginRegistry
GradTap = _inspect.GradTap
compute_channel_equalization = _inspect.compute_channel_equalization
recommend_precision_map = _inspect.recommend_precision_map
scan_non_finite = _inspect.scan_non_finite
analyze_param_spectral = _inspect.analyze_param_spectral
analyze_param_distribution = _inspect.analyze_param_distribution
analyze_param_delta = _inspect.analyze_param_delta
analyze_hessian_matrix = _inspect.analyze_hessian_matrix
linear_cka = _inspect.linear_cka
orthogonal_procrustes = _inspect.orthogonal_procrustes
analyze_attention_weights = _inspect.analyze_attention_weights
analyze_moe_routing = _inspect.analyze_moe_routing
analyze_spike_rates = _inspect.analyze_spike_rates
analyze_logit_entropy = _inspect.analyze_logit_entropy
JacobianLens = _inspect.JacobianLens
GradientChecker = _inspect.GradientChecker
NormChecker = _inspect.NormChecker
DiagnosticsSuite = _inspect.DiagnosticsSuite

__all__ = [
    "JacobianSpectrumReport",
    "LayerIsometryRecord",
    "DynamicalIsometryProfile",
    "SensitivityMapReport",
    "GradientCheckReport",
    "AdjointCheckReport",
    "HessianSymmetryReport",
    "DeterminismCheckReport",
    "TensorNormMetrics",
    "LayerNormHealth",
    "DiagnosticFinding",
    "LayerFlowRatio",
    "NormCheckReport",
    "QuantSensitivityForensics",
    "ActivationDistributionProbe",
    "GradConflictAnalyzer",
    "GradScaleAndSnrAnalyzer",
    "OnlineWelfordState",
    "TelemetryCollector",
    "InspectReport",
    "ProbeWeaveDirective",
    "ProbeSessionStream",
    "ProbeSession",
    "ActiveSessionRegistry",
    "PluginRegistry",
    "GradTap",
    "compute_channel_equalization",
    "recommend_precision_map",
    "scan_non_finite",
    "analyze_param_spectral",
    "analyze_param_distribution",
    "analyze_param_delta",
    "analyze_hessian_matrix",
    "linear_cka",
    "orthogonal_procrustes",
    "analyze_attention_weights",
    "analyze_moe_routing",
    "analyze_spike_rates",
    "analyze_logit_entropy",
    "JacobianLens",
    "GradientChecker",
    "NormChecker",
    "DiagnosticsSuite",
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

from synop.l4_nn_inspect.inspect_editor import (
    ActivationAudit,
    GradAuditReport,
    GradParamAudit,
    ModelAuditReport,
    TensorAuditReport,
    WeightAuditConfig,
    WeightEditReceipt,
    WeightEditor,
    audit_activations,
    audit_grads,
    audit_model,
    audit_tensor,
    blend_weights,
    patch_weights,
    project_out_direction,
    rank1_update,
    reinit_rows,
    rescale_spectral,
    restore_weights,
    snapshot_weights,
)
