"""SynOP Layer 3b (`synop-inspect`): Spectral/Delta/Grad/Hessian Forensics, SmoothQuant & Reports."""

from synop._core import inspect as _inspect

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
]
