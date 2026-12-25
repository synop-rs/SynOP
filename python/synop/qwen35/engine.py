"""Clean zero-NumPy Python facade over Rust `synop._core.serve.Qwen35Engine` and
`synop._core.compute` TurboQuant × PagedAttention / Qwen3.5 hybrid primitives.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Sequence, Tuple

from synop._core import Tensor as _CoreTensor
from synop._core import compute as _compute
from synop._core import from_dlpack as _from_dlpack
from synop._core import serve as _serve

HYBRID_KV_MODES: Tuple[str, ...] = (
    "f32_paged",
    "int8_paged",
    "fp8_paged",
    "turboquant_2bit_qjl",
    "turboquant_3bit_fast",
    "turboquant_3bit_qjl",
    "turboquant_4bit_fast",
    "turboquant_4bit_qjl",
)


def turboquant_allocate_kv(
    num_blocks: int,
    block_size: int,
    num_kv_heads: int,
    head_dim: int,
    *,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
    device: Any = None,
) -> Dict[str, Any]:
    """Allocates physical paged TurboQuant KV buffers on CPU or CUDA."""
    return _compute.turboquant_allocate_kv(
        int(num_blocks),
        int(block_size),
        int(num_kv_heads),
        int(head_dim),
        int(bits_k),
        int(bits_v),
        bool(enable_qjl_k),
        int(layer_idx),
        device,
    )


def turboquant_paged_kv_scatter(
    k_new: _CoreTensor,
    v_new: _CoreTensor,
    slot_mapping: _CoreTensor,
    k_packed: _CoreTensor,
    v_packed: _CoreTensor,
    k_norms: _CoreTensor,
    v_norms: _CoreTensor,
    *,
    k_qjl_signs: Optional[_CoreTensor] = None,
    k_qjl_gammas: Optional[_CoreTensor] = None,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> None:
    """Scatters new F32 K/V tokens into TurboQuant physical pages in-place."""
    _compute.turboquant_paged_kv_scatter(
        k_new,
        v_new,
        slot_mapping,
        k_packed,
        v_packed,
        k_norms,
        v_norms,
        k_qjl_signs,
        k_qjl_gammas,
        int(bits_k),
        int(bits_v),
        bool(enable_qjl_k),
        int(layer_idx),
    )


def turboquant_paged_attention_splitk(
    q: _CoreTensor,
    k_packed: _CoreTensor,
    v_packed: _CoreTensor,
    k_norms: _CoreTensor,
    v_norms: _CoreTensor,
    block_tables: _CoreTensor,
    context_lens: _CoreTensor,
    *,
    k_qjl_signs: Optional[_CoreTensor] = None,
    k_qjl_gammas: Optional[_CoreTensor] = None,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
    num_splits: int = 1,
    scale: Optional[float] = None,
) -> Tuple[_CoreTensor, _CoreTensor]:
    """Fused Zero-Inverse-Rotation TurboQuant PagedAttention + Split-K FlashDecoding."""
    return _compute.turboquant_paged_attention_splitk(
        q,
        k_packed,
        v_packed,
        k_norms,
        v_norms,
        block_tables,
        context_lens,
        k_qjl_signs,
        k_qjl_gammas,
        int(bits_k),
        int(bits_v),
        bool(enable_qjl_k),
        int(layer_idx),
        int(num_splits),
        scale,
    )


def turboquant_dequantize_slots(
    slot_mapping: _CoreTensor,
    k_packed: _CoreTensor,
    v_packed: _CoreTensor,
    k_norms: _CoreTensor,
    v_norms: _CoreTensor,
    head_dim: int,
    *,
    bits_k: int = 3,
    bits_v: int = 3,
    enable_qjl_k: bool = True,
    layer_idx: int = 0,
) -> Tuple[_CoreTensor, _CoreTensor]:
    """Reconstructs F32 K/V vectors for diagnostic / distortion checks."""
    return _compute.turboquant_dequantize_slots(
        slot_mapping,
        k_packed,
        v_packed,
        k_norms,
        v_norms,
        int(head_dim),
        int(bits_k),
        int(bits_v),
        bool(enable_qjl_k),
        int(layer_idx),
    )


def qwen35_rmsnorm_zero_centered(
    x: _CoreTensor, weight: _CoreTensor, eps: float = 1e-6
) -> _CoreTensor:
    return _compute.qwen35_rmsnorm_zero_centered(x, weight, float(eps))


def qwen35_rmsnorm_gated(
    x: _CoreTensor, gate: _CoreTensor, weight: _CoreTensor, eps: float = 1e-6
) -> _CoreTensor:
    return _compute.qwen35_rmsnorm_gated(x, gate, weight, float(eps))


def qwen35_partial_mrope(
    q: _CoreTensor,
    k: _CoreTensor,
    pos_thw: _CoreTensor,
    *,
    rotary_dim: int = 64,
    rope_theta: float = 10_000_000.0,
    mrope_section: Tuple[int, int, int] = (11, 11, 10),
) -> Tuple[_CoreTensor, _CoreTensor]:
    return _compute.qwen35_partial_mrope(
        q, k, pos_thw, int(rotary_dim), float(rope_theta), tuple(int(v) for v in mrope_section)
    )


def qwen35_causal_conv1d_silu(
    x: _CoreTensor, weight: _CoreTensor, conv_state: _CoreTensor
) -> _CoreTensor:
    return _compute.qwen35_causal_conv1d_silu(x, weight, conv_state)


def qwen35_gated_deltanet_recurrence(
    q: _CoreTensor,
    k: _CoreTensor,
    v: _CoreTensor,
    a: _CoreTensor,
    b: _CoreTensor,
    a_log: _CoreTensor,
    dt_bias: _CoreTensor,
    state: _CoreTensor,
) -> _CoreTensor:
    return _compute.qwen35_gated_deltanet_recurrence(q, k, v, a, b, a_log, dt_bias, state)


def _torch_tensor_to_synop(t: Any, device: Any = None) -> _CoreTensor:
    """Zero-NumPy conversion from a PyTorch tensor to a native SynOP `Tensor`."""
    import torch

    t_det = t.detach().contiguous()
    if t_det.dtype in (torch.float32, torch.bfloat16, torch.float16, torch.int32, torch.int64, torch.uint8):
        try:
            return _from_dlpack(t_det)
        except Exception:
            pass
    t_cpu = t_det.float().cpu().contiguous()
    flat = t_cpu.reshape(-1).tolist()
    return _CoreTensor.from_list(flat, list(t_cpu.shape), device=device)


class Qwen35Engine:
    """Production Qwen3.5-4B Hybrid Serving Engine (`TurboQuant × PagedAttention` + `Gated DeltaNet`).

    Wraps the pure-Rust `synop._core.serve.Qwen35Engine` with ergonomic loaders for:
    - Official HuggingFace sharded `.safetensors` directories (`from_hf_dir`)
    - Live HuggingFace `transformers` `Qwen3_5ForConditionalGeneration` instances (`from_transformers`)
    - Random benchmarks & unit tests (`new_random`)
    """

    def __init__(self, core_engine: Any) -> None:
        self._core = core_engine

    @classmethod
    def from_hf_dir(
        cls,
        dir_path: str,
        *,
        kv_mode: str = "tq3_qjl",
        num_blocks: int = 512,
        block_size: int = 16,
        num_splits: int = 0,
        weight_dtype: str = "bfloat16",
        load_vision: bool = True,
        load_mtp: bool = True,
        device: Any = None,
    ) -> "Qwen35Engine":
        core = _serve.Qwen35Engine.from_hf_dir(
            str(dir_path),
            kv_mode=kv_mode,
            num_blocks=int(num_blocks),
            block_size=int(block_size),
            num_splits=int(num_splits),
            weight_dtype=weight_dtype,
            load_vision=bool(load_vision),
            load_mtp=bool(load_mtp),
            device=device,
        )
        return cls(core)

    @classmethod
    def new_random(
        cls,
        preset: str = "tiny",
        *,
        kv_mode: str = "tq3_qjl",
        num_blocks: int = 64,
        block_size: int = 16,
        num_splits: int = 0,
        weight_dtype: str = "float32",
        enable_mtp: bool = False,
        seed: int = 42,
        device: Any = None,
    ) -> "Qwen35Engine":
        core = _serve.Qwen35Engine.new_random(
            preset=preset,
            kv_mode=kv_mode,
            num_blocks=int(num_blocks),
            block_size=int(block_size),
            num_splits=int(num_splits),
            weight_dtype=weight_dtype,
            enable_mtp=bool(enable_mtp),
            seed=int(seed),
            device=device,
        )
        return cls(core)

    @classmethod
    def from_state_dict(
        cls,
        config: Dict[str, Any] | str,
        state_dict: Dict[str, _CoreTensor],
        *,
        kv_mode: str = "tq3_qjl",
        num_blocks: int = 64,
        block_size: int = 16,
        num_splits: int = 0,
        weight_dtype: str = "float32",
        enable_mtp: bool = False,
        device: Any = None,
    ) -> "Qwen35Engine":
        cfg_json = config if isinstance(config, str) else json.dumps(config)
        core = _serve.Qwen35Engine.from_state_dict(
            cfg_json,
            state_dict,
            kv_mode=kv_mode,
            num_blocks=int(num_blocks),
            block_size=int(block_size),
            num_splits=int(num_splits),
            weight_dtype=weight_dtype,
            enable_mtp=bool(enable_mtp),
            device=device,
        )
        return cls(core)

    @classmethod
    def from_transformers(
        cls,
        hf_model: Any,
        *,
        kv_mode: str = "tq3_qjl",
        num_blocks: int = 256,
        block_size: int = 16,
        num_splits: int = 0,
        weight_dtype: str = "float32",
        enable_mtp: bool = False,
        device: Any = None,
    ) -> "Qwen35Engine":
        """Converts a live HuggingFace `Qwen3_5ForConditionalGeneration` (or `Qwen3_5ForCausalLM`)
        directly into a native Rust `Qwen35Engine` via zero-copy DLPack / pure-Python transfer.
        """
        cfg_dict = hf_model.config.to_dict()
        sd = {k: _torch_tensor_to_synop(v, device=device) for k, v in hf_model.state_dict().items()}
        return cls.from_state_dict(
            cfg_dict,
            sd,
            kv_mode=kv_mode,
            num_blocks=num_blocks,
            block_size=block_size,
            num_splits=num_splits,
            weight_dtype=weight_dtype,
            enable_mtp=enable_mtp,
            device=device,
        )

    def prefill(self, seq_id: int, input_ids: Sequence[int]) -> _CoreTensor:
        return self._core.prefill(int(seq_id), [int(x) for x in input_ids])

    def prefill_multimodal(
        self,
        seq_id: int,
        input_ids: Sequence[int],
        visual_embeds: _CoreTensor,
        image_token_id: int,
        pos_thw: _CoreTensor,
        next_rope_pos: int,
    ) -> _CoreTensor:
        return self._core.prefill_multimodal(
            int(seq_id),
            [int(x) for x in input_ids],
            visual_embeds,
            int(image_token_id),
            pos_thw,
            int(next_rope_pos),
        )

    def decode_step_batch(
        self, seq_ids: Sequence[int], token_ids: Sequence[int]
    ) -> _CoreTensor:
        return self._core.decode_step_batch(
            [int(s) for s in seq_ids], [int(t) for t in token_ids]
        )

    def decode_step_mtp(self, seq_id: int, current_token: int) -> Tuple[List[int], bool]:
        return self._core.decode_step_mtp(int(seq_id), int(current_token))

    def encode_vision(
        self, pixel_values: _CoreTensor, grid_thw: Sequence[Tuple[int, int, int]]
    ) -> _CoreTensor:
        return self._core.encode_vision(
            pixel_values, [(int(t), int(h), int(w)) for t, h, w in grid_thw]
        )

    def generate(
        self,
        seq_id: int,
        prompt_ids: Sequence[int],
        *,
        max_new_tokens: int = 64,
        temperature: float = 0.0,
        top_p: float = 1.0,
        eos_token_ids: Optional[Sequence[int]] = None,
        seed: int = 42,
        use_mtp: bool = False,
    ) -> Tuple[List[int], Dict[str, Any]]:
        eos = None if eos_token_ids is None else [int(x) for x in eos_token_ids]
        return self._core.generate(
            int(seq_id),
            [int(x) for x in prompt_ids],
            max_new_tokens=int(max_new_tokens),
            temperature=float(temperature),
            top_p=float(top_p),
            eos_token_ids=eos,
            seed=int(seed),
            use_mtp=bool(use_mtp),
        )

    def free_sequence(self, seq_id: int) -> None:
        self._core.free_sequence(int(seq_id))

    def memory_stats(self) -> Dict[str, Any]:
        return self._core.memory_stats()

    def config_summary(self) -> Dict[str, Any]:
        return self._core.config_summary()
