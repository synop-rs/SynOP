"""End-to-end Python verification for SynOP's model-agnostic composable serving matrix."""

from __future__ import annotations

import math
import torch

import synop
from synop import serving_combos as sc


def _cos(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


def test_decoupled_turboquant_flash_sink_paged() -> None:
    torch.manual_seed(42)
    h_q, h_kv, d = 16, 4, 256
    s_q, s_kv = 4, 32

    q_4d = torch.randn(1, s_q, h_q, d)
    k_3d = torch.randn(s_kv, h_kv, d)
    v_3d = torch.randn(s_kv, h_kv, d)
    k_tq, v_tq = sc.turboquant_quantize_kv(
        synop.from_dlpack(k_3d), synop.from_dlpack(v_3d), bits_k=3, bits_v=3, enable_qjl_k=True
    )
    out_fl, _ = sc.turboquant_flash_attention(
        synop.from_dlpack(q_4d), k_tq, v_tq, is_causal=True, bits_k=3, bits_v=3, enable_qjl_k=True
    )
    assert tuple(out_fl.shape) == (1, s_q, h_q, d)

    # Attention Sink (4 FP32 sinks + 16 TQ3 window) vs exact FP32 Attention Sink
    q_dec = q_4d[0, 0:1].contiguous()
    ks, vs = k_3d[:4].contiguous(), v_3d[:4].contiguous()
    kw, vw = k_3d[-16:].contiguous(), v_3d[-16:].contiguous()
    kw_tq, vw_tq = sc.turboquant_quantize_kv(
        synop.from_dlpack(kw), synop.from_dlpack(vw), bits_k=3, bits_v=3, enable_qjl_k=True
    )
    o_ref, _ = sc.attention_sink_decode(
        synop.from_dlpack(q_dec),
        synop.from_dlpack(ks),
        synop.from_dlpack(vs),
        synop.from_dlpack(kw),
        synop.from_dlpack(vw),
    )
    o_tq, _ = sc.turboquant_sink_attention(
        synop.from_dlpack(q_dec),
        synop.from_dlpack(ks),
        synop.from_dlpack(vs),
        kw_tq,
        vw_tq,
        bits_k=3,
        bits_v=3,
        enable_qjl_k=True,
    )
    cos = _cos(torch.from_dlpack(o_ref).reshape(-1).tolist(), torch.from_dlpack(o_tq).reshape(-1).tolist())
    assert cos > 0.96, f"sink FP32+TQ3 cos={cos}"


def test_composable_kv_cache_matrix() -> None:
    combos = sc.list_serving_combinations()
    assert ("flash", "tq3_qjl") in combos
    assert ("paged", "tq3_qjl") in combos
    assert ("sink", "tq3_qjl") in combos
    assert ("paged_sink", "tq3_qjl") in combos
    assert len(combos) >= 30

    torch.manual_seed(7)
    qp = torch.randn(20, 8, 64)
    kp = torch.randn(20, 2, 64)
    vp = torch.randn(20, 2, 64)
    qd = torch.randn(1, 8, 64)
    kd = torch.randn(1, 2, 64)
    vd = torch.randn(1, 2, 64)

    for mode, codec in [
        ("flash", "f32"),
        ("flash", "tq3_qjl"),
        ("paged", "f32"),
        ("paged", "int8"),
        ("paged", "fp8_e4m3"),
        ("paged", "tq3_qjl"),
        ("sink", "f32"),
        ("sink", "tq3_qjl"),
        ("paged_sink", "tq3_qjl"),
    ]:
        c = sc.ComposableKvCache(
            mode=mode, codec=codec, num_layers=1, num_kv_heads=2, head_dim=64,
            block_size=4, num_blocks=32, num_splits=2, num_sink_tokens=4, window_size=8,
        )
        c.init_sequence(1)
        c.begin_append(1, 20)
        _ = c.prefill_layer(0, 1, synop.from_dlpack(qp), synop.from_dlpack(kp), synop.from_dlpack(vp))
        c.begin_append(1, 1)
        o = c.decode_layer_batch(0, [1], synop.from_dlpack(qd), synop.from_dlpack(kd), synop.from_dlpack(vd))
        assert tuple(o.shape) == (1, 8, 64)
        st = c.memory_stats()
        assert st["combo_label"].startswith(mode)
        c.free_sequence(1)


if __name__ == "__main__":
    test_decoupled_turboquant_flash_sink_paged()
    test_composable_kv_cache_matrix()
    print("ALL COMPOSABLE SERVING MATRIX PYTHON TESTS PASSED!")
