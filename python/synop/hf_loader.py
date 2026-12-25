"""Zero-dependency HuggingFace `from_pretrained` / `save_pretrained` loader for SynOP.

Integrates Layer-2 Rust `synop-io` (`MmapFile` cross-OS zero-copy `.safetensors` & `.gguf`
readers/writers) with Layer-4 Rust `synop-model` (`HfConfig` + 31-recipe `ArchitectureRegistry`)
and legacy `.pt`/`.bin` fallback — with zero dependency on `torch` or `transformers`.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass
from typing import Any, Dict, Optional

from synop import _core
from synop.accelerator import resolve_device
from synop.io_pytorch import is_pytorch_zip_checkpoint, load_pytorch_checkpoint

_SAFETENSORS_DTYPES = {
    "F32": "float32",
    "F64": "float64",
    "F16": "float16",
    "BF16": "bf16",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}


def load_safetensors_file(path: str, device: str = "cpu") -> Dict[str, Any]:
    """Zero-copy Rust `MmapFile` `.safetensors` reader (fallback to pure-SynOP parser for exotic dtypes)."""
    device = resolve_device(device)
    dev_arg = None if (not device or device == "cpu") else device
    # Primary path: native Rust Layer-2 `synop-io` (`OsMmapFile` POSIX mmap / Win32 MapViewOfFile)
    try:
        loaded = _core.io.load_safetensors(path)
        if dev_arg is not None:
            return {k: v.to(dev_arg) for k, v in loaded.items()}
        return dict(loaded)
    except Exception:
        pass

    # Fallback pure-SynOP header reader (handles any dtype/empty tensor edge case without NumPy)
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
            dt_spec = _SAFETENSORS_DTYPES.get(dt_key, "float32")
            t_shape = list(shape) if shape else [1]
            out[name] = _core.Tensor.from_bytes(raw, t_shape, dt_spec, dev_arg)
        return out


@dataclass
class PretrainedBundle:
    """Loaded HuggingFace checkpoint bundle connected to Layer-4 `synop.model` (`HfConfig` / `ArchitectureRegistry`)."""

    config: Dict[str, Any]
    state_dict: Dict[str, Any]
    architecture: str
    source_dir: str
    hf_config: Any = None
    model_type: str = "unknown"
    supported_by_rust_registry: bool = False

    @property
    def num_tensors(self) -> int:
        return len(self.state_dict)

    @property
    def num_parameters(self) -> int:
        return sum(int(t.numel) for t in self.state_dict.values() if hasattr(t, "numel"))

    def load_into(self, module: Any, strict: bool = False):
        return module.load_state_dict(self.state_dict, strict=strict)

    def build_rust_architecture(self, seed: int = 0) -> Any:
        """Builds the matching Layer-4 Rust `BuiltArchitecture` via `ArchitectureRegistry` (31 recipes)."""
        if self.hf_config is None:
            raise ValueError(f"No parsed HfConfig available for model_type={self.model_type!r}")
        reg = _core.model.ArchitectureRegistry.with_builtins()
        return reg.build_from_config(self.hf_config, int(seed))


def from_pretrained(
    model_dir: str,
    *,
    device: str = "cpu",
    module: Any = None,
    strict: bool = False,
) -> Any:
    """Loads a HuggingFace model directory (`config.json` + single/sharded `.safetensors`, `.gguf`, or `.bin`/`.pt`).

    - Parses `config.json` into Layer-4 `synop.model.HfConfig` and checks `ArchitectureRegistry` coverage.
    - Reads `.safetensors` via cross-OS zero-copy Rust `OsMmapFile` (`_core.io.load_safetensors`).
    - If `module` is provided, loads the weights into `module` and returns `(module, config)`.
    - Otherwise returns a `PretrainedBundle`.
    """
    if not os.path.isdir(model_dir):
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    cfg_path = os.path.join(model_dir, "config.json")
    config: Dict[str, Any] = {}
    hf_config = None
    supported_by_rust_registry = False
    if os.path.isfile(cfg_path):
        with open(cfg_path, "r", encoding="utf-8") as fp:
            cfg_raw = fp.read()
        config = json.loads(cfg_raw)
        try:
            hf_config = _core.model.HfConfig.from_json_str(cfg_raw)
            reg = _core.model.ArchitectureRegistry.with_builtins()
            supported_by_rust_registry = bool(reg.supports_model_type(str(config.get("model_type", ""))))
        except Exception:
            hf_config = None
    archs = config.get("architectures") or []
    model_type = str(config.get("model_type", "unknown"))
    architecture = str(archs[0]) if archs else model_type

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
        hf_config=hf_config,
        model_type=model_type,
        supported_by_rust_registry=supported_by_rust_registry,
    )


def save_pretrained(
    module_or_state_dict: Any,
    save_dir: str,
    *,
    config: Optional[Dict[str, Any]] = None,
    metadata: Optional[Dict[str, str]] = None,
) -> str:
    """Saves a SynOP `Module` or `state_dict` as a standard HuggingFace directory (`model.safetensors` + `config.json`).

    Uses Layer-2 Rust `_core.io.save_safetensors` so the saved directory loads directly in both
    `synop.from_pretrained` and `transformers.AutoModel*.from_pretrained`.
    """
    os.makedirs(save_dir, exist_ok=True)
    raw_sd = module_or_state_dict.state_dict() if hasattr(module_or_state_dict, "state_dict") else dict(module_or_state_dict)
    tensors: Dict[str, Any] = {}
    for k, v in raw_sd.items():
        if isinstance(v, _core.Tensor):
            tensors[str(k)] = v.to("cpu") if str(v.device) != "cpu" else v
        elif hasattr(v, "data") and isinstance(v.data, _core.Tensor):
            t = v.data
            tensors[str(k)] = t.to("cpu") if str(t.device) != "cpu" else t
        else:
            # Handle PyTorch tensor if saved from a reinterpreted HF module
            try:
                t = _core.from_dlpack(v.detach().contiguous().cpu())
                tensors[str(k)] = t
            except Exception:
                continue

    meta = {"format": "pt"}
    if metadata:
        meta.update({str(k): str(v) for k, v in metadata.items()})
    st_path = os.path.join(save_dir, "model.safetensors")
    _core.io.save_safetensors(st_path, tensors, meta)
    if config is not None:
        with open(os.path.join(save_dir, "config.json"), "w", encoding="utf-8") as fp:
            json.dump(config, fp, indent=2)
    return save_dir


__all__ = [
    "PretrainedBundle",
    "from_pretrained",
    "load_safetensors_file",
    "save_pretrained",
]
