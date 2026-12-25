"""Layer 2 (`synop-io`) — Zero-dep Safetensors v1 & GGUF v3 checkpoint I/O."""

from __future__ import annotations

from synop._core import io as _io

GGML_TYPE_F32 = _io.GGML_TYPE_F32
GGML_TYPE_F16 = _io.GGML_TYPE_F16
GGML_TYPE_BF16 = _io.GGML_TYPE_BF16
GGML_TYPE_Q4_0 = _io.GGML_TYPE_Q4_0
GGML_TYPE_Q8_0 = _io.GGML_TYPE_Q8_0
GGML_TYPE_Q4_K = _io.GGML_TYPE_Q4_K
GGML_TYPE_Q5_K = _io.GGML_TYPE_Q5_K
GGML_TYPE_Q6_K = _io.GGML_TYPE_Q6_K
GGML_TYPE_IQ2_XXS = _io.GGML_TYPE_IQ2_XXS

GgufTensorInfo = _io.GgufTensorInfo
GgufWriter = _io.GgufWriter
GgufFile = _io.GgufFile
MmapFile = _io.MmapFile

serialize_safetensors = _io.serialize_safetensors
deserialize_safetensors = _io.deserialize_safetensors
save_safetensors = _io.save_safetensors
load_safetensors = _io.load_safetensors
ggml_type_to_storage_format = _io.ggml_type_to_storage_format
ggml_tensor_byte_len = _io.ggml_tensor_byte_len
build_sample_indices = _io.build_sample_indices
parallel_batch_indices = _io.parallel_batch_indices
map_parallel_batches = _io.map_parallel_batches

__all__ = [
    "GGML_TYPE_F32",
    "GGML_TYPE_F16",
    "GGML_TYPE_BF16",
    "GGML_TYPE_Q4_0",
    "GGML_TYPE_Q8_0",
    "GGML_TYPE_Q4_K",
    "GGML_TYPE_Q5_K",
    "GGML_TYPE_Q6_K",
    "GGML_TYPE_IQ2_XXS",
    "GgufTensorInfo",
    "GgufWriter",
    "GgufFile",
    "MmapFile",
    "serialize_safetensors",
    "deserialize_safetensors",
    "save_safetensors",
    "load_safetensors",
    "ggml_type_to_storage_format",
    "ggml_tensor_byte_len",
    "build_sample_indices",
    "parallel_batch_indices",
    "map_parallel_batches",
]
