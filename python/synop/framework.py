"""SynOP Layer 6 (`synop-framework::core`): TrainConfig, GradAccum, Callbacks & Checkpoints."""

from __future__ import annotations

from typing import Any, Mapping, Protocol, runtime_checkable

from synop._core import framework as _fw

TrainConfig = _fw.TrainConfig
GradAccumController = _fw.GradAccumController
InMemoryCheckpointStore = _fw.InMemoryCheckpointStore
HistoryCallback = _fw.HistoryCallback
CallbackChain = _fw.CallbackChain
StepSummary = _fw.StepSummary
TrainRunSummary = _fw.TrainRunSummary
clip_grad_norm_l2 = _fw.clip_grad_norm_l2


@runtime_checkable
class CheckpointPort(Protocol):
    """Open Python SPI for checkpoint persistence (S3, local safetensors, in-memory, etc.)."""

    def save(
        self,
        tag: str,
        step: int,
        weight_generation: int,
        params: Mapping[str, list[float]],
        metrics: Mapping[str, float] | None = None,
        extras: Mapping[str, bytes] | None = None,
    ) -> str: ...
    def load(self, tag: str) -> dict[str, Any]: ...
    def list_tags(self) -> list[str]: ...


__all__ = [
    "TrainConfig",
    "GradAccumController",
    "InMemoryCheckpointStore",
    "HistoryCallback",
    "CallbackChain",
    "StepSummary",
    "TrainRunSummary",
    "CheckpointPort",
    "clip_grad_norm_l2",
]
