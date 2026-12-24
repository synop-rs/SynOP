"""Async Prefetch DataLoader — background H2D staging overlapping data prep with GPU compute."""

from __future__ import annotations

import queue
import threading
from typing import Any, Iterable, Iterator, Optional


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


__all__ = ["AsyncPrefetchDataLoader"]
