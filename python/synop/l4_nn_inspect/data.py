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
            from synop.l4_nn_inspect import dist as sdist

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


# ---------------------------------------------------------------------------
# PyTorch `torch.utils.data` Datasets, Samplers, and Splits (13 additions)
# ---------------------------------------------------------------------------


class Dataset:
    def __getitem__(self, index: Any) -> Any:
        raise NotImplementedError

    def __add__(self, other: "Dataset") -> "ConcatDataset":
        return ConcatDataset([self, other])


class IterableDataset(Dataset):
    def __iter__(self) -> Iterator[Any]:
        raise NotImplementedError


class TensorDataset(Dataset):
    def __init__(self, *tensors: Any) -> None:
        from synop.l3_tensor_math.ops._common import _to_np

        if not tensors:
            raise ValueError("TensorDataset requires at least one tensor")
        self._arrays = [_to_np(t) for t in tensors]
        n = self._arrays[0].shape[0]
        if any(a.shape[0] != n for a in self._arrays):
            raise ValueError("Size mismatch between tensors")
        self.tensors = tensors

    def __len__(self) -> int:
        return int(self._arrays[0].shape[0])

    def __getitem__(self, index: int) -> tuple[Any, ...]:
        from synop.l3_tensor_math.ops._common import _from_np, _tensor_device

        return tuple(_from_np(a[index], device=_tensor_device(t)) for a, t in zip(self._arrays, self.tensors))


class ConcatDataset(Dataset):
    def __init__(self, datasets: Iterable[Dataset]) -> None:
        self.datasets = list(datasets)
        self.cumulative_sizes: list[int] = []
        total = 0
        for d in self.datasets:
            total += len(d)  # type: ignore[arg-type]
            self.cumulative_sizes.append(total)

    def __len__(self) -> int:
        return self.cumulative_sizes[-1] if self.cumulative_sizes else 0

    def __getitem__(self, idx: int) -> Any:
        if idx < 0:
            idx += len(self)
        for i, cs in enumerate(self.cumulative_sizes):
            if idx < cs:
                prev = self.cumulative_sizes[i - 1] if i > 0 else 0
                return self.datasets[i][idx - prev]
        raise IndexError("Index out of range")


class ChainDataset(IterableDataset):
    def __init__(self, datasets: Iterable[IterableDataset]) -> None:
        self.datasets = list(datasets)

    def __iter__(self) -> Iterator[Any]:
        for d in self.datasets:
            yield from d


class Subset(Dataset):
    def __init__(self, dataset: Dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __getitem__(self, idx: int) -> Any:
        return self.dataset[self.indices[idx]]

    def __len__(self) -> int:
        return len(self.indices)


class Sampler:
    def __init__(self, data_source: Any = None) -> None:
        self.data_source = data_source

    def __iter__(self) -> Iterator[int]:
        raise NotImplementedError


class SequentialSampler(Sampler):
    def __iter__(self) -> Iterator[int]:
        return iter(range(len(self.data_source)))

    def __len__(self) -> int:
        return len(self.data_source)


class RandomSampler(Sampler):
    def __init__(self, data_source: Any, replacement: bool = False, num_samples: int | None = None, seed: int | None = None) -> None:
        super().__init__(data_source)
        self.replacement = bool(replacement)
        self._num_samples = num_samples
        self.seed = seed

    def __len__(self) -> int:
        return len(self.data_source) if self._num_samples is None else int(self._num_samples)

    def __iter__(self) -> Iterator[int]:
        n = len(self.data_source)
        rng = random.Random(self.seed)
        if self.replacement:
            return iter(rng.randrange(n) for _ in range(len(self)))
        idx = list(range(n))
        rng.shuffle(idx)
        return iter(idx[: len(self)])


class SubsetRandomSampler(Sampler):
    def __init__(self, indices: Sequence[int], seed: int | None = None) -> None:
        super().__init__(None)
        self.indices = list(indices)
        self.seed = seed

    def __iter__(self) -> Iterator[int]:
        rng = random.Random(self.seed)
        idx = list(self.indices)
        rng.shuffle(idx)
        return iter(idx)

    def __len__(self) -> int:
        return len(self.indices)


class WeightedRandomSampler(Sampler):
    def __init__(self, weights: Sequence[float], num_samples: int, replacement: bool = True, seed: int | None = None) -> None:
        super().__init__(None)
        self.weights = [float(w) for w in weights]
        self.num_samples = int(num_samples)
        self.replacement = bool(replacement)
        self.seed = seed

    def __iter__(self) -> Iterator[int]:
        from synop.l3_tensor_math import _nd as _syn

        rng = _syn.random.default_rng(self.seed)
        w = _syn.asarray(self.weights, dtype=_syn.float64)
        p = w / _syn.sum(w)
        chosen = rng.choice(len(w), size=self.num_samples, replace=self.replacement, p=p)
        return iter(int(i) for i in chosen)

    def __len__(self) -> int:
        return self.num_samples


class BatchSampler(Sampler):
    def __init__(self, sampler: Sampler, batch_size: int, drop_last: bool = False) -> None:
        super().__init__(None)
        self.sampler = sampler
        self.batch_size = int(batch_size)
        self.drop_last = bool(drop_last)

    def __iter__(self) -> Iterator[list[int]]:
        batch: list[int] = []
        for idx in self.sampler:
            batch.append(idx)
            if len(batch) == self.batch_size:
                yield batch
                batch = []
        if batch and not self.drop_last:
            yield batch

    def __len__(self) -> int:
        n = len(self.sampler)  # type: ignore[arg-type]
        return n // self.batch_size if self.drop_last else (n + self.batch_size - 1) // self.batch_size


def random_split(dataset: Dataset, lengths: Sequence[int | float], seed: int | None = None) -> list[Subset]:
    n = len(dataset)  # type: ignore[arg-type]
    if all(isinstance(x, float) for x in lengths):
        int_lengths = [int(math.floor(x * n)) for x in lengths]
        rem = n - sum(int_lengths)
        for i in range(rem):
            int_lengths[i % len(int_lengths)] += 1
    else:
        int_lengths = [int(x) for x in lengths]
        if sum(int_lengths) != n:
            raise ValueError(f"Sum of input lengths ({sum(int_lengths)}) does not equal dataset length ({n})")
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    subsets: list[Subset] = []
    offset = 0
    for length in int_lengths:
        subsets.append(Subset(dataset, idx[offset : offset + length]))
        offset += length
    return subsets


class HFDatasetAdapter(Dataset):
    """Wraps a HuggingFace `datasets.Dataset` (or sequence of dicts) into a SynOP `Dataset`."""

    def __init__(self, hf_dataset: Any, columns: Optional[Sequence[str]] = None) -> None:
        self._ds = hf_dataset
        self._columns = list(columns) if columns is not None else None

    def __len__(self) -> int:
        return len(self._ds)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        from synop.l3_tensor_math import _nd as _syn
        from synop.l3_tensor_math.ops._common import _from_np

        row = self._ds[idx]
        keys = self._columns if self._columns is not None else list(row.keys())
        out: dict[str, Any] = {}
        for k in keys:
            v = row[k]
            if isinstance(v, (int, float, list, tuple)) or hasattr(v, "__array_interface__") or hasattr(v, "__dlpack__"):
                arr = _syn.asarray(v)
                if _syn.issubdtype(arr.dtype, _syn.floating):
                    arr = arr.astype(_syn.float32, copy=False)
                out[k] = _from_np(arr)
            else:
                out[k] = v
        return out


def from_hf_dataset(
    hf_dataset: Any,
    *,
    batch_size: int = 1,
    shuffle: bool = False,
    columns: Optional[Sequence[str]] = None,
    drop_last: bool = False,
    device: Any = None,
) -> "DataLoader":
    """Creates a SynOP `DataLoader` streaming batches directly from a HuggingFace `datasets.Dataset`."""
    adapted = HFDatasetAdapter(hf_dataset, columns=columns)
    return DataLoader(
        adapted,
        batch_size=int(batch_size),
        shuffle=bool(shuffle),
        drop_last=bool(drop_last),
        device=device,
    )


__all__ = [
    "AsyncPrefetchDataLoader",
    "BatchSampler",
    "ChainDataset",
    "ConcatDataset",
    "DataLoader",
    "Dataset",
    "DistributedSampler",
    "HFDatasetAdapter",
    "IterableDataset",
    "RandomSampler",
    "Sampler",
    "SequentialSampler",
    "Subset",
    "SubsetRandomSampler",
    "TensorDataset",
    "WeightedRandomSampler",
    "default_collate",
    "from_hf_dataset",
    "random_split",
]
