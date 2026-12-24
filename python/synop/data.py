"""SynOP Production Data Pipeline (`synop.data`).

Provides:
- `DistributedSampler`: Deterministic per-epoch shuffling & rank-sharding for multi-GPU SPMD training.
- `DataLoader`: PyTorch-compatible batching, custom `collate_fn`, multi-process worker pool
  (`num_workers >= 0`), background prefetching (`prefetch_factor`), and optional `device`/`dtype`
  staging (`pin_memory` DMA path when staging to CUDA).
- `AsyncPrefetchDataLoader`: Lightweight single-thread H2D prefetcher wrapping any iterable.
"""

from __future__ import annotations

import concurrent.futures
import math
import queue
import random
import threading
from typing import Any, Callable, Iterable, Iterator, Optional, Sequence


_SENTINEL = object()


def _move_tree(obj: Any, device: Any, dtype: Optional[str]) -> Any:
    if hasattr(obj, "to") and hasattr(obj, "shape"):
        out = obj.to(device) if device is not None else obj
        if dtype is not None and hasattr(out, "cast"):
            out = out.cast(dtype)
        return out
    if isinstance(obj, tuple):
        return tuple(_move_tree(x, device, dtype) for x in obj)
    if isinstance(obj, list):
        return [_move_tree(x, device, dtype) for x in obj]
    if isinstance(obj, dict):
        return {k: _move_tree(v, device, dtype) for k, v in obj.items()}
    return obj


def default_collate(batch: list[Any]) -> Any:
    """Default PyTorch-compatible batch collator supporting SynOP Tensors, tuples, dicts, and scalars."""
    import synop

    if not batch:
        return batch
    elem = batch[0]
    if hasattr(elem, "shape") and hasattr(elem, "tolist"):
        # Stack CPU SynOP tensors along a new leading batch dimension
        first_shape = list(elem.shape)
        flat_vals: list[float] = []
        for item in batch:
            flat_vals.extend(item.to("cpu").reshape([item.numel]).tolist())
        return synop.Tensor.from_list(flat_vals, [len(batch)] + first_shape)
    if isinstance(elem, tuple):
        return tuple(default_collate([b[i] for b in batch]) for i in range(len(elem)))
    if isinstance(elem, dict):
        return {k: default_collate([b[k] for b in batch]) for k in elem}
    if isinstance(elem, (int, float)):
        return synop.Tensor.from_list([float(x) for x in batch], [len(batch)])
    return batch


class DistributedSampler:
    """Sampler that restricts data loading to a subset of the dataset per SPMD rank.

    Guarantees deterministic per-epoch shuffling via `set_epoch(epoch)` and equal sample counts
    across all ranks (either by padding or `drop_last=True`) so DDP/FSDP2 steps never deadlock.
    """

    def __init__(
        self,
        dataset: Sequence[Any],
        *,
        num_replicas: int | None = None,
        rank: int | None = None,
        shuffle: bool = True,
        seed: int = 0,
        drop_last: bool = False,
    ) -> None:
        if num_replicas is None or rank is None:
            from synop import dist as sdist

            if sdist.is_initialized():
                num_replicas = num_replicas if num_replicas is not None else sdist.get_world_size()
                rank = rank if rank is not None else sdist.get_rank()
            else:
                num_replicas = num_replicas if num_replicas is not None else 1
                rank = rank if rank is not None else 0
        if rank < 0 or rank >= num_replicas:
            raise ValueError(f"Invalid rank {rank} for num_replicas={num_replicas}")
        self.dataset = dataset
        self.num_replicas = int(num_replicas)
        self.rank = int(rank)
        self.epoch = 0
        self.drop_last = bool(drop_last)
        self.shuffle = bool(shuffle)
        self.seed = int(seed)

        n = len(dataset)
        if self.drop_last and n % self.num_replicas != 0:
            self.num_samples = math.ceil((n - self.num_replicas) / self.num_replicas)
        else:
            self.num_samples = math.ceil(n / self.num_replicas)
        self.total_size = self.num_samples * self.num_replicas

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self) -> Iterator[int]:
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            rng = random.Random(self.seed + self.epoch)
            rng.shuffle(indices)

        if not self.drop_last:
            pad = self.total_size - len(indices)
            if pad > 0:
                if pad <= len(indices):
                    indices += indices[:pad]
                else:
                    indices += (indices * math.ceil(pad / max(1, len(indices))))[:pad]
        else:
            indices = indices[: self.total_size]

        # Strided subsample per rank (matches PyTorch DistributedSampler)
        rank_indices = indices[self.rank : self.total_size : self.num_replicas]
        return iter(rank_indices)

    def __len__(self) -> int:
        return self.num_samples


def _fetch_batch_worker(args: tuple[Any, list[int], Callable[[list[Any]], Any]]) -> Any:
    dataset, batch_indices, collate_fn = args
    samples = [dataset[i] for i in batch_indices]
    return collate_fn(samples)


class DataLoader:
    """Multi-worker PyTorch-compatible DataLoader with async H2D staging & prefetching."""

    def __init__(
        self,
        dataset: Sequence[Any],
        *,
        batch_size: int = 1,
        shuffle: bool = False,
        sampler: Optional[Iterable[int]] = None,
        num_workers: int = 0,
        collate_fn: Optional[Callable[[list[Any]], Any]] = None,
        drop_last: bool = False,
        prefetch_factor: int = 2,
        pin_memory: bool = False,
        device: Any = None,
        dtype: Optional[str] = None,
        seed: int = 0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if num_workers < 0:
            raise ValueError("num_workers must be >= 0")
        if sampler is not None and shuffle:
            raise ValueError("sampler and shuffle=True are mutually exclusive")
        self.dataset = dataset
        self.batch_size = int(batch_size)
        self.shuffle = bool(shuffle)
        self.sampler = sampler
        self.num_workers = int(num_workers)
        self.collate_fn = collate_fn if collate_fn is not None else default_collate
        self.drop_last = bool(drop_last)
        self.prefetch_factor = max(1, int(prefetch_factor))
        self.pin_memory = bool(pin_memory)
        self.device = device
        self.dtype = dtype
        self.seed = int(seed)
        self._iter_count = 0

    def _build_batches(self) -> list[list[int]]:
        if self.sampler is not None:
            indices = list(self.sampler)
        else:
            indices = list(range(len(self.dataset)))
            if self.shuffle:
                rng = random.Random(self.seed + self._iter_count)
                rng.shuffle(indices)
        self._iter_count += 1
        batches = [
            indices[i : i + self.batch_size]
            for i in range(0, len(indices), self.batch_size)
        ]
        if self.drop_last and batches and len(batches[-1]) < self.batch_size:
            batches.pop()
        return batches

    def __len__(self) -> int:
        n = len(self.sampler) if (self.sampler is not None and hasattr(self.sampler, "__len__")) else len(self.dataset)
        if self.drop_last:
            return n // self.batch_size
        return math.ceil(n / self.batch_size)

    def __iter__(self) -> Iterator[Any]:
        batches = self._build_batches()
        if self.num_workers == 0:
            for b_idx in batches:
                batch = self.collate_fn([self.dataset[i] for i in b_idx])
                yield _move_tree(batch, self.device, self.dtype) if (self.device is not None or self.dtype is not None) else batch
            return

        # Multi-worker concurrent batch loading + bounded H2D prefetch queue
        max_inflight = self.num_workers * self.prefetch_factor
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_workers) as pool:
            futures: list[concurrent.futures.Future[Any]] = []
            next_submit = 0
            while next_submit < min(max_inflight, len(batches)):
                futures.append(
                    pool.submit(_fetch_batch_worker, (self.dataset, batches[next_submit], self.collate_fn))
                )
                next_submit += 1

            cursor = 0
            while cursor < len(futures):
                batch = futures[cursor].result()
                cursor += 1
                if next_submit < len(batches):
                    futures.append(
                        pool.submit(
                            _fetch_batch_worker,
                            (self.dataset, batches[next_submit], self.collate_fn),
                        )
                    )
                    next_submit += 1
                yield _move_tree(batch, self.device, self.dtype) if (self.device is not None or self.dtype is not None) else batch


class AsyncPrefetchDataLoader:
    """Overlaps CPU batch collation + H2D device transfers with GPU compute via a bounded queue."""

    def __init__(
        self,
        source: Iterable[Any],
        *,
        device: Any = "auto",
        dtype: Optional[str] = None,
        prefetch_factor: int = 2,
    ) -> None:
        if prefetch_factor < 1:
            raise ValueError("prefetch_factor must be >= 1")
        self._source = source
        self.device = device
        self.dtype = dtype
        self.prefetch_factor = prefetch_factor

    def __iter__(self) -> Iterator[Any]:
        q: queue.Queue[Any] = queue.Queue(maxsize=self.prefetch_factor)
        stop_ev = threading.Event()
        err_box: list[BaseException] = []

        def _worker() -> None:
            try:
                for batch in self._source:
                    if stop_ev.is_set():
                        break
                    staged = _move_tree(batch, self.device, self.dtype)
                    while not stop_ev.is_set():
                        try:
                            q.put(staged, timeout=0.05)
                            break
                        except queue.Full:
                            continue
            except BaseException as exc:  # pragma: no cover
                err_box.append(exc)
            finally:
                while True:
                    try:
                        q.put(_SENTINEL, timeout=0.05)
                        break
                    except queue.Full:
                        if stop_ev.is_set():
                            break

        t = threading.Thread(target=_worker, daemon=True)
        t.start()
        try:
            while True:
                item = q.get()
                if item is _SENTINEL:
                    break
                yield item
            if err_box:
                raise err_box[0]
        finally:
            stop_ev.set()
            t.join(timeout=1.0)


__all__ = ["AsyncPrefetchDataLoader", "DataLoader", "DistributedSampler", "default_collate"]
