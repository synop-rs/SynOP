"""Zero-dependency PyTorch `.pt` / `.pth` checkpoint loader (`torch` NOT required).

Parses PyTorch's ZIP archive format (`data.pkl` + `data/<storage_key>` binary blobs)
via a restricted `pickle.Unpickler` that reconstructs `torch._utils._rebuild_tensor_v2`
and `torch._utils._rebuild_parameter` directly into `synop.Tensor` objects.
"""

from __future__ import annotations

import collections
import io
import pickle
import zipfile
from typing import Any, Dict, Optional, Tuple

from synop import _core, _nd as _syn
from synop.accelerator import resolve_device
from synop.ops._common import _from_np

# Map PyTorch storage class names -> (SynOP dtype or bf16 sentinel, bytes_per_element)
_TORCH_STORAGE_TYPES: Dict[str, Tuple[Any, int]] = {
    "FloatStorage": (_syn.float32, 4),
    "DoubleStorage": (_syn.float64, 8),
    "HalfStorage": (_syn.float16, 2),
    "BFloat16Storage": ("bf16", 2),
    "LongStorage": (_syn.int64, 8),
    "IntStorage": (_syn.int32, 4),
    "ShortStorage": (_syn.int16, 2),
    "CharStorage": (_syn.int8, 1),
    "ByteStorage": (_syn.uint8, 1),
    "BoolStorage": (_syn.bool_, 1),
    "ComplexFloatStorage": (_syn.complex64, 8),
    "ComplexDoubleStorage": (_syn.complex128, 16),
}


class _StoragePlaceholder:
    def __init__(self, dtype_spec: Any, itemsize: int, key: str, numel: int) -> None:
        self.dtype_spec = dtype_spec
        self.itemsize = itemsize
        self.key = key
        self.numel = numel


def _bf16_bytes_to_f32(raw: bytes, count: int) -> _syn.SynArray:
    import struct
    u16 = struct.unpack(f"<{count}H", raw[: count * 2])
    f32_bytes = b"".join(struct.pack("<I", u << 16) for u in u16)
    return _syn.frombuffer(f32_bytes, dtype=_syn.float32, count=count)


def _rebuild_tensor_v2(
    storage: _StoragePlaceholder,
    storage_offset: int,
    size: Tuple[int, ...],
    stride: Tuple[int, ...],
    requires_grad: bool = False,
    backward_hooks: Any = None,
    metadata: Any = None,
    *,
    _archive: zipfile.ZipFile,
    _prefix: str,
    _device: str,
):
    raw = _archive.read(f"{_prefix}data/{storage.key}")
    shape = tuple(int(s) for s in size)
    expected_contig_strides: list[int] = []
    acc = 1
    for s in reversed(shape):
        expected_contig_strides.append(acc)
        acc *= max(s, 1)
    expected_contig_strides.reverse()

    # Fast native Rust zero-copy-parse path for contiguous storages (including BF16/F16/F32/F64/I64)
    is_contiguous = (not shape) or (tuple(int(x) for x in stride) == tuple(expected_contig_strides))
    if is_contiguous:
        dt_name = str(storage.dtype_spec) if isinstance(storage.dtype_spec, str) else getattr(storage.dtype_spec, "name", "")
        bpe_map = {
            "bf16": 2, "float16": 2, "f16": 2, "float32": 4, "f32": 4, "float64": 8, "f64": 8,
            "int64": 8, "i64": 8, "int32": 4, "i32": 4, "int16": 2, "i16": 2, "int8": 1, "i8": 1,
            "uint8": 1, "u8": 1, "bool": 1,
        }
        bpe = bpe_map.get(dt_name)
        if bpe is not None:
            t_shape = list(shape) if shape else [1]
            n_elems = 1
            for d in t_shape:
                n_elems *= d
            byte_start = int(storage_offset) * bpe
            byte_end = byte_start + n_elems * bpe
            if byte_end <= len(raw):
                dev_arg = None if (not _device or _device == "cpu") else _device
                return _core.Tensor.from_bytes(raw[byte_start:byte_end], t_shape, dt_name, dev_arg)

    if isinstance(storage.dtype_spec, str) and storage.dtype_spec == "bf16":
        flat = _bf16_bytes_to_f32(raw, storage.numel)
    else:
        flat = _syn.frombuffer(raw, dtype=storage.dtype_spec, count=storage.numel)

    if not shape:
        arr = _syn.array([flat[int(storage_offset)]], dtype=flat.dtype)
    elif is_contiguous:
        n = int(_syn.prod(shape))
        arr = flat[int(storage_offset) : int(storage_offset) + n].reshape(shape).copy()
    else:
        byte_strides = tuple(int(st) * flat.itemsize for st in stride)
        base = flat[int(storage_offset) :]
        arr = _syn.lib.stride_tricks.as_strided(base, shape=shape, strides=byte_strides).copy()

    t = _from_np(arr, device=_device)
    if isinstance(storage.dtype_spec, str) and storage.dtype_spec == "bf16" and hasattr(t, "cast"):
        try:
            t = t.cast("bf16")
        except Exception:
            pass
    return t


def _rebuild_parameter(data: Any, requires_grad: bool = True, backward_hooks: Any = None):
    return data


def is_pytorch_zip_checkpoint(f: Any) -> bool:
    """Detects whether `f` (path or seekable file-like) is a PyTorch ZIP `.pt`/`.pth` archive."""
    try:
        if hasattr(f, "read") and hasattr(f, "seek"):
            pos = f.tell()
            magic = f.read(4)
            f.seek(pos)
            if magic != b"PK\x03\x04":
                return False
            with zipfile.ZipFile(f, "r") as zf:
                names = zf.namelist()
            f.seek(pos)
            return any(n.endswith("data.pkl") for n in names)
        else:
            if not zipfile.is_zipfile(f):
                return False
            with zipfile.ZipFile(f, "r") as zf:
                return any(n.endswith("data.pkl") for n in zf.namelist())
    except Exception:
        return False


def load_pytorch_checkpoint(f: Any, map_location: Optional[str] = None) -> Any:
    """Loads a PyTorch `.pt`/`.pth` ZIP checkpoint directly into `synop.Tensor` objects without importing `torch`."""
    device = resolve_device(str(map_location) if map_location is not None else "cpu")

    with zipfile.ZipFile(f, "r") as zf:
        pkl_entries = [n for n in zf.namelist() if n.endswith("data.pkl")]
        if not pkl_entries:
            raise ValueError("Not a valid PyTorch ZIP checkpoint (missing data.pkl)")
        pkl_name = pkl_entries[0]
        prefix = pkl_name[: -len("data.pkl")]
        pkl_bytes = zf.read(pkl_name)

        class _SafeTorchUnpickler(pickle.Unpickler):
            def find_class(self, module: str, name: str) -> Any:
                if module == "collections" and name == "OrderedDict":
                    return collections.OrderedDict
                if module == "torch" and name in _TORCH_STORAGE_TYPES:
                    return name
                if module == "torch._utils" and name == "_rebuild_tensor_v2":
                    return lambda storage, offset, size, stride, rg=False, hooks=None, meta=None: _rebuild_tensor_v2(
                        storage,
                        offset,
                        size,
                        stride,
                        rg,
                        hooks,
                        meta,
                        _archive=zf,
                        _prefix=prefix,
                        _device=device,
                    )
                if module == "torch._utils" and name == "_rebuild_parameter":
                    return _rebuild_parameter
                if module == "torch._utils" and name == "_rebuild_parameter_with_state":
                    return lambda data, rg, hooks, state: data
                if module == "builtins" and name in ("set", "frozenset", "slice", "complex", "bytearray"):
                    return __builtins__[name] if isinstance(__builtins__, dict) else getattr(__builtins__, name)
                raise pickle.UnpicklingError(f"Unsupported global in checkpoint: {module}.{name}")

            def persistent_load(self, saved_id: Any) -> Any:
                if isinstance(saved_id, tuple) and len(saved_id) >= 5 and saved_id[0] == "storage":
                    storage_type, key, _loc, numel = saved_id[1], str(saved_id[2]), saved_id[3], int(saved_id[4])
                    dtype_spec, itemsize = _TORCH_STORAGE_TYPES.get(str(storage_type), (_syn.float32, 4))
                    return _StoragePlaceholder(dtype_spec, itemsize, key, numel)
                raise pickle.UnpicklingError(f"Unsupported persistent_id: {saved_id!r}")

        return _SafeTorchUnpickler(io.BytesIO(pkl_bytes)).load()


__all__ = ["is_pytorch_zip_checkpoint", "load_pytorch_checkpoint"]
