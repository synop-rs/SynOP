"""SynOP Layer 5 (`synop-serve`): Stateless Sampler, Logit Warpers, Prefix Radix Cache, Calibrated Decisions, Governance & Offload KV."""

from __future__ import annotations

from typing import Any, Sequence

from synop._core import serve as _serve

MSA2_OFFLOAD_BLOCK_TOKENS = _serve.MSA2_OFFLOAD_BLOCK_TOKENS
MSA2_OFFLOAD_HEAD_DIM = _serve.MSA2_OFFLOAD_HEAD_DIM
MSA2_OFFLOAD_PAGE_BYTES = _serve.MSA2_OFFLOAD_PAGE_BYTES
SamplingParams = _serve.SamplingParams
StopCriteriaEvaluator = _serve.StopCriteriaEvaluator
StatelessTokenSampler = _serve.StatelessTokenSampler
LogitProcessorChain = _serve.LogitProcessorChain
ByteVocabDetokenizer = _serve.ByteVocabDetokenizer
GrammarBitmaskFsm = _serve.GrammarBitmaskFsm
KvBlockQuantDesc = _serve.KvBlockQuantDesc
PagedKvPool = _serve.PagedKvPool
KvCacheManager = _serve.KvCacheManager
PrefixRadixCache = _serve.PrefixRadixCache
LockFreeHdrHistogram = _serve.LockFreeHdrHistogram
TokenBudgetPlanner = _serve.TokenBudgetPlanner
ContinuousBatchScheduler = _serve.ContinuousBatchScheduler
AdmissionGovernanceController = _serve.AdmissionGovernanceController
OffloadedSparseKvPrefetcher = _serve.OffloadedSparseKvPrefetcher
DecodeGraphBucketRunner = _serve.DecodeGraphBucketRunner
StateSlotHandle = _serve.StateSlotHandle
PagedStatePool = _serve.PagedStatePool
OnlineSequenceStateTable = _serve.OnlineSequenceStateTable
PreemptionCoordinator = _serve.PreemptionCoordinator
LiveTelemetrySidecar = _serve.LiveTelemetrySidecar
BoundedTelemetryRing = _serve.BoundedTelemetryRing
DisaggConfig = _serve.DisaggConfig
InProcessKvTransferBackend = _serve.InProcessKvTransferBackend
DisaggregatedKvTransferPort = _serve.DisaggregatedKvTransferPort
WeightHotSwapCoordinator = _serve.WeightHotSwapCoordinator
MultiLoraBatchDispatcher = _serve.MultiLoraBatchDispatcher
SpeculativeDecodeCoordinator = _serve.SpeculativeDecodeCoordinator
FrontierSpeculativeBridge = _serve.FrontierSpeculativeBridge
InMemoryFrameTransport = _serve.InMemoryFrameTransport
OnlineSubgraphRecSysHook = _serve.OnlineSubgraphRecSysHook
PipelineRegistry = _serve.PipelineRegistry
ServingEngine = _serve.ServingEngine
apply_no_repeat_ngram = _serve.apply_no_repeat_ngram
monotonic_now_ns = _serve.monotonic_now_ns
serve_enum_catalog = _serve.serve_enum_catalog


def score_decision_candidates(
    raw_log_scores: Sequence[float],
    temperature: float = 1.0,
    ordinal_levels: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Normalizes candidate raw log-scores at `temperature` into calibrated decision statistics.

    When `ordinal_levels` is supplied, also computes `levels`, `best_level`, `expected_score`,
    `score_variance`, and `score_std`.
    """
    levels = None if ordinal_levels is None else [float(v) for v in ordinal_levels]
    return _serve.score_decision_candidates(
        [float(v) for v in raw_log_scores],
        temperature=float(temperature),
        ordinal_levels=levels,
    )


def compute_calibration_metrics(
    probs_batch: Sequence[Sequence[float]],
    targets: Sequence[int],
    num_bins: int = 15,
) -> dict[str, Any]:
    """Computes exact multi-class calibration metrics (`accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll`)."""
    return _serve.compute_calibration_metrics(
        [[float(p) for p in row] for row in probs_batch],
        [int(t) for t in targets],
        num_bins=int(num_bins),
    )


def fit_temperature_newton(
    logits_batch: Sequence[Sequence[float]],
    targets: Sequence[int],
    max_iters: int = 50,
) -> float:
    """Fits optimal scalar temperature `T > 0` minimizing batch NLL via damped Newton-Raphson."""
    return float(
        _serve.fit_temperature_newton(
            [[float(z) for z in row] for row in logits_batch],
            [int(t) for t in targets],
            max_iters=int(max_iters),
        )
    )


def evaluate_escalation_gate(
    probs: Sequence[float],
    min_confidence: float = 0.70,
    min_margin: float = 0.15,
    max_normalized_entropy: float = 0.65,
) -> dict[str, Any]:
    """Evaluates System-1 fast-accept vs System-2 escalation gating over calibrated candidate probabilities."""
    return _serve.evaluate_escalation_gate(
        [float(p) for p in probs],
        min_confidence=float(min_confidence),
        min_margin=float(min_margin),
        max_normalized_entropy=float(max_normalized_entropy),
    )


def recurrent_kv_effective_slots(mode: str, max_loops: int) -> int:
    """Returns effective KV layer slots for looped / recurrent-depth models (`'per_loop'` -> `max_loops`, `'last_loop'` -> `1`)."""
    return int(_serve.recurrent_kv_effective_slots(mode, int(max_loops)))


def subcubic_dyadic_eviction_order(num_groups: int) -> list[int]:
    """Computes SubCubic-LLM (`arXiv:2612.40290`) binary-partition midpoint dyadic eviction order over `[0, num_groups)`."""
    return [int(g) for g in _serve.subcubic_dyadic_eviction_order(int(num_groups))]


__all__ = [
    "MSA2_OFFLOAD_BLOCK_TOKENS",
    "MSA2_OFFLOAD_HEAD_DIM",
    "MSA2_OFFLOAD_PAGE_BYTES",
    "SamplingParams",
    "StopCriteriaEvaluator",
    "StatelessTokenSampler",
    "LogitProcessorChain",
    "ByteVocabDetokenizer",
    "GrammarBitmaskFsm",
    "KvBlockQuantDesc",
    "PagedKvPool",
    "KvCacheManager",
    "PrefixRadixCache",
    "LockFreeHdrHistogram",
    "TokenBudgetPlanner",
    "ContinuousBatchScheduler",
    "AdmissionGovernanceController",
    "OffloadedSparseKvPrefetcher",
    "DecodeGraphBucketRunner",
    "StateSlotHandle",
    "PagedStatePool",
    "OnlineSequenceStateTable",
    "PreemptionCoordinator",
    "LiveTelemetrySidecar",
    "BoundedTelemetryRing",
    "DisaggConfig",
    "InProcessKvTransferBackend",
    "DisaggregatedKvTransferPort",
    "WeightHotSwapCoordinator",
    "MultiLoraBatchDispatcher",
    "SpeculativeDecodeCoordinator",
    "FrontierSpeculativeBridge",
    "InMemoryFrameTransport",
    "OnlineSubgraphRecSysHook",
    "PipelineRegistry",
    "ServingEngine",
    "apply_no_repeat_ngram",
    "monotonic_now_ns",
    "serve_enum_catalog",
    "score_decision_candidates",
    "compute_calibration_metrics",
    "fit_temperature_newton",
    "evaluate_escalation_gate",
    "recurrent_kv_effective_slots",
    "subcubic_dyadic_eviction_order",
]
