"""Zero-dependency HuggingFace `from_pretrained` model/checkpoint loader for SynOP.

Loads any HuggingFace model directory containing `config.json` + single or sharded
`*.safetensors` / `pytorch_model*.bin` / `*.pt` weights directly into `synop.Tensor`
state dicts (and optionally into a `synop.nn.Module`), with zero dependency on `torch`
or `transformers`.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from synop.io_pytorch import _bf16_bytes_to_f32, is_pytorch_zip_checkpoint, load_pytorch_checkpoint
from synop.ops._common import _from_np

_SAFETENSORS_DTYPES = {
    "F32": np.float32,
    "F64": np.float64,
    "F16": np.float16,
    "BF16": "bf16",
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


def load_safetensors_file(path: str, device: str = "cpu") -> Dict[str, Any]:
    """Pure-Python zero-dependency `.safetensors` reader supporting F32/F64/F16/BF16/I64/I32/I16/I8/U8/BOOL."""
    if device == "auto":
        from synop.accelerator import current_accelerator
        device = current_accelerator() or "cpu"
    with open(path, "rb") as fp:
        header_len = struct.unpack("<Q", fp.read(8))[0]
        header = json.loads(fp.read(header_len).decode("utf-8"))
        data_offset = 8 + header_len
        out: Dict[str, Any] = {}
        for name, meta in header.items():
            if name == "__metadata__":
                continue
            dt_key = meta["dtype"]
            shape = tuple(int(s) for s in meta["shape"])
            start, end = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
            fp.seek(data_offset + start)
            raw = fp.read(end - start)
            dt_spec = _SAFETENSORS_DTYPES.get(dt_key, np.float32)
            numel = int(np.prod(shape)) if shape else 1
            if dt_spec == "bf16":
                arr = _bf16_bytes_to_f32(raw, numel).reshape(shape if shape else (1,))
                t = _from_np(arr, device=device)
                if hasattr(t, "cast"):
                    try:
                        t = t.cast("bf16")
                    except Exception:
                        pass
            else:
                arr = np.frombuffer(raw, dtype=dt_spec, count=numel).reshape(shape if shape else (1,)).copy()
                t = _from_np(arr, device=device)
            out[name] = t
        return out


@dataclass
class PretrainedBundle:
    """Loaded HuggingFace checkpoint bundle ready for `synop.nn` models."""

    config: Dict[str, Any]
    state_dict: Dict[str, Any]
    architecture: str
    source_dir: str

    @property
    def num_tensors(self) -> int:
        return len(self.state_dict)

    @property
    def num_parameters(self) -> int:
        return sum(int(t.numel) for t in self.state_dict.values() if hasattr(t, "numel"))

    def load_into(self, module: Any, strict: bool = False):
        return module.load_state_dict(self.state_dict, strict=strict)


def from_pretrained(
    model_dir: str,
    *,
    device: str = "cpu",
    module: Any = None,
    strict: bool = False,
) -> Any:
    """Loads a HuggingFace model directory (`config.json` + single/sharded `.safetensors` or `.bin`/`.pt`).

    - If `module` is provided, loads the weights into `module` and returns `(module, config)`.
    - Otherwise returns a `PretrainedBundle(config, state_dict, architecture, source_dir)`.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    cfg_path = os.path.join(model_dir, "config.json")
    config: Dict[str, Any] = {}
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as fp:
            config = json.load(fp)
    archs = config.get("architectures") or []
    architecture = str(archs[0]) if archs else str(config.get("model_type", "unknown"))

    state_dict: Dict[str, Any] = {}
    st_index = os.path.join(model_dir, "model.safetensors.index.json")
    single_st = os.path.join(model_dir, "model.safetensors")
    bin_index = os.path.join(model_dir, "pytorch_model.bin.index.json")
    single_bin = os.path.join(model_dir, "pytorch_model.bin")

    if os.path.isfile(st_index):
        with open(st_index, "r", encoding="utf-8") as fp:
            idx = json.load(fp)
        shards = sorted(set(idx.get("weight_map", {}).values()))
        for shard in shards:
            state_dict.update(load_safetensors_file(os.path.join(model_dir, shard), device=device))
    elif os.path.isfile(single_st):
        state_dict.update(load_safetensors_file(single_st, device=device))
    elif os.path.isfile(bin_index):
        with open(bin_index, "r", encoding="utf-8") as fp:
            idx = json.load(fp)
        shards = sorted(set(idx.get("weight_map", {}).values()))
        for shard in shards:
            state_dict.update(load_pytorch_checkpoint(os.path.join(model_dir, shard), map_location=device))
    elif os.path.isfile(single_bin) and is_pytorch_zip_checkpoint(single_bin):
        state_dict.update(load_pytorch_checkpoint(single_bin, map_location=device))
    else:
        # Fallback: scan any *.safetensors or *.pt/*.pth files in directory
        files = sorted(os.listdir(model_dir))
        st_files = [f for f in files if f.endswith(".safetensors")]
        pt_files = [f for f in files if f.endswith((".pt", ".pth", ".bin"))]
        for f in st_files:
            state_dict.update(load_safetensors_file(os.path.join(model_dir, f), device=device))
        if not state_dict:
            for f in pt_files:
                full = os.path.join(model_dir, f)
                if is_pytorch_zip_checkpoint(full):
                    state_dict.update(load_pytorch_checkpoint(full, map_location=device))

    if module is not None:
        module.load_state_dict(state_dict, strict=strict)
        return module, config
    return PretrainedBundle(
        config=config,
        state_dict=state_dict,
        architecture=architecture,
        source_dir=model_dir,
    )


__all__ = ["PretrainedBundle", "from_pretrained", "load_safetensors_file"]
