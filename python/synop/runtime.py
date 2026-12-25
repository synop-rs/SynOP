"""`synop.runtime` — Shared Python SPIs for policy backends, rollout engines & weight sync.

Shared across `synop.supervised`, `synop.alignment`, `synop.distill`, and `synop.rl`.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable


@runtime_checkable
class PolicyBackend(Protocol):
    """Open Python SPI for trainable policies (SynOP, PyTorch/FSDP, LoRA, or remote workers)."""

    def compute_log_probs(self, samples: Sequence[Any]) -> list[list[float]]: ...
    def apply_step(
        self,
        samples: Sequence[Any],
        grad_signals: Sequence[Sequence[float]],
        learning_rate: float,
    ) -> float: ...
    def weight_generation(self) -> int: ...


@runtime_checkable
class RolloutBackend(Protocol):
    """Open Python SPI for local or remote rollout samplers (vLLM, SGLang, DiT, Audio LM)."""

    def generate(self, prompts: Sequence[Any], group_size: int) -> list[Any]: ...


@runtime_checkable
class WeightSyncPort(Protocol):
    """Open Python SPI for publishing updated policy weights to inference/rollout servers."""

    def sync_weights(self, generation: int, params: Mapping[str, Any]) -> int: ...


__all__ = [
    "PolicyBackend",
    "RolloutBackend",
    "WeightSyncPort",
]
