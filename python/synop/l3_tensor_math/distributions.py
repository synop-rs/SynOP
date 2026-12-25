"""Probability Distributions (`synop.distributions`) — Normal, Categorical, Bernoulli, KL.

Supports `sample()`, `rsample()` (reparameterization trick), `log_prob()`, `entropy()`,
and analytical `kl_divergence()` on both CPU and CUDA `synop.Tensor`s.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

import synop
from synop._core import Tensor

_LOG_2PI = math.log(2.0 * math.pi)
_EPS = 1e-7


def _as_tensor(val: Tensor | float | int, ref: Tensor | None = None) -> Tensor:
    if isinstance(val, Tensor):
        return val
    dev = ref.device if ref is not None else "cpu"
    shape = list(ref.shape) if ref is not None else [1]
    n = 1
    for d in shape:
        n *= int(d)
    return Tensor.from_list([float(val)] * n, shape, device=dev)


def _randn_like(ref: Tensor, sample_shape: Sequence[int] = ()) -> Tensor:
    shape = list(sample_shape) + list(ref.shape)
    n = 1
    for d in shape:
        n *= int(d)
    data = [random.gauss(0.0, 1.0) for _ in range(n)]
    return Tensor.from_list(data, shape, device=ref.device)


def _rand_like(ref: Tensor, sample_shape: Sequence[int] = ()) -> Tensor:
    shape = list(sample_shape) + list(ref.shape)
    n = 1
    for d in shape:
        n *= int(d)
    data = [random.random() for _ in range(n)]
    return Tensor.from_list(data, shape, device=ref.device)


class Distribution:
    """Base class for probability distributions."""

    def sample(self, sample_shape: Sequence[int] = ()) -> Tensor:
        raise NotImplementedError

    def rsample(self, sample_shape: Sequence[int] = ()) -> Tensor:
        raise NotImplementedError(f"{type(self).__name__} does not implement rsample()")

    def log_prob(self, value: Tensor) -> Tensor:
        raise NotImplementedError

    def entropy(self) -> Tensor:
        raise NotImplementedError


class Normal(Distribution):
    """Univariate / independent Normal distribution parameterized by `loc` and `scale`."""

    def __init__(self, loc: Tensor | float, scale: Tensor | float) -> None:
        if isinstance(loc, Tensor):
            self.loc = loc
            self.scale = _as_tensor(scale, ref=loc)
        elif isinstance(scale, Tensor):
            self.scale = scale
            self.loc = _as_tensor(loc, ref=scale)
        else:
            self.loc = Tensor.from_list([float(loc)], [1])
            self.scale = Tensor.from_list([float(scale)], [1])

    @property
    def mean(self) -> Tensor:
        return self.loc

    @property
    def stddev(self) -> Tensor:
        return self.scale

    @property
    def variance(self) -> Tensor:
        return self.scale * self.scale

    def rsample(self, sample_shape: Sequence[int] = ()) -> Tensor:
        eps = _randn_like(self.loc, sample_shape)
        if sample_shape:
            # Broadcast loc/scale across leading sample_shape via repeat
            lead = [1] * len(sample_shape)
            loc_b = self.loc.reshape(lead + list(self.loc.shape)).repeat(
                list(sample_shape) + [1] * len(self.loc.shape)
            )
            scale_b = self.scale.reshape(lead + list(self.scale.shape)).repeat(
                list(sample_shape) + [1] * len(self.scale.shape)
            )
            return loc_b + eps * scale_b
        return self.loc + eps * self.scale

    def sample(self, sample_shape: Sequence[int] = ()) -> Tensor:
        return self.rsample(sample_shape)

    def log_prob(self, value: Tensor) -> Tensor:
        var = self.scale * self.scale
        log_scale = self.scale.log()
        diff = value - self.loc
        return -((diff * diff) / (var * 2.0)) - log_scale - (0.5 * _LOG_2PI)

    def entropy(self) -> Tensor:
        return 0.5 + 0.5 * _LOG_2PI + self.scale.log()


class Bernoulli(Distribution):
    """Bernoulli distribution parameterized by `probs` or `logits`."""

    def __init__(self, probs: Tensor | None = None, logits: Tensor | None = None) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("Bernoulli requires exactly one of `probs` or `logits`")
        if probs is not None:
            self.probs = probs.clamp(_EPS, 1.0 - _EPS)
            self.logits = (self.probs / (1.0 - self.probs)).log()
        else:
            assert logits is not None
            self.logits = logits
            self.probs = logits.sigmoid().clamp(_EPS, 1.0 - _EPS)

    @property
    def mean(self) -> Tensor:
        return self.probs

    @property
    def variance(self) -> Tensor:
        return self.probs * (1.0 - self.probs)

    def sample(self, sample_shape: Sequence[int] = ()) -> Tensor:
        u = _rand_like(self.probs, sample_shape)
        p = self.probs
        if sample_shape:
            lead = [1] * len(sample_shape)
            p = p.reshape(lead + list(p.shape)).repeat(
                list(sample_shape) + [1] * len(p.shape)
            )
        return (u < p).cast("f32")

    def log_prob(self, value: Tensor) -> Tensor:
        return value * self.probs.log() + (1.0 - value) * (1.0 - self.probs).log()

    def entropy(self) -> Tensor:
        p = self.probs
        q = 1.0 - p
        return -(p * p.log() + q * q.log())


class Categorical(Distribution):
    """Categorical distribution over `{0, ..., K-1}` parameterized by `probs` or `logits`."""

    def __init__(self, probs: Tensor | None = None, logits: Tensor | None = None) -> None:
        if (probs is None) == (logits is None):
            raise ValueError("Categorical requires exactly one of `probs` or `logits`")
        if logits is not None:
            self.logits = logits
            self.probs = logits.softmax().clamp(_EPS, 1.0)
        else:
            assert probs is not None
            norm = probs.sum(dim=len(probs.shape) - 1, keepdim=True)
            self.probs = (probs / norm).clamp(_EPS, 1.0)
            self.logits = self.probs.log()

    def sample(self, sample_shape: Sequence[int] = ()) -> Tensor:
        shape = list(self.probs.shape)
        k = shape[-1]
        batch_shape = shape[:-1]
        batch_n = 1
        for d in batch_shape:
            batch_n *= int(d)
        cdf = self.probs.cumsum(dim=-1).cpu().tolist()
        s_n = 1
        for d in sample_shape:
            s_n *= int(d)
        out: list[int] = []
        for _ in range(s_n):
            for b in range(batch_n):
                u = random.random()
                base = b * k
                picked = k - 1
                for j in range(k):
                    if u <= cdf[base + j]:
                        picked = j
                        break
                out.append(picked)
        out_shape = list(sample_shape) + (batch_shape if batch_shape else [1])
        return Tensor.from_u32_list(out, out_shape, device=self.probs.device)

    def log_prob(self, value: Tensor) -> Tensor:
        log_p = self.probs.log()
        idx = value.cast("u32").unsqueeze(-1)
        gathered = log_p.gather(-1, idx)
        return gathered.squeeze(-1)

    def entropy(self) -> Tensor:
        p = self.probs
        return -(p * p.log()).sum(dim=len(p.shape) - 1, keepdim=False)


def kl_divergence(p: Distribution, q: Distribution) -> Tensor:
    """Analytical KL divergence `KL(p || q)` for supported distribution pairs."""
    if isinstance(p, Normal) and isinstance(q, Normal):
        var_ratio = (p.scale / q.scale) ** 2.0
        t1 = ((p.loc - q.loc) / q.scale) ** 2.0
        return (var_ratio + t1 - 1.0 - var_ratio.log()) * 0.5
    if isinstance(p, Bernoulli) and isinstance(q, Bernoulli):
        t1 = p.probs * (p.probs / q.probs).log()
        t2 = (1.0 - p.probs) * ((1.0 - p.probs) / (1.0 - q.probs)).log()
        return t1 + t2
    if isinstance(p, Categorical) and isinstance(q, Categorical):
        t = p.probs * (p.probs.log() - q.probs.log())
        return t.sum(dim=len(p.probs.shape) - 1, keepdim=False)
    raise NotImplementedError(
        f"kl_divergence not implemented for ({type(p).__name__}, {type(q).__name__})"
    )


__all__ = [
    "Distribution",
    "Normal",
    "Bernoulli",
    "Categorical",
    "kl_divergence",
]
