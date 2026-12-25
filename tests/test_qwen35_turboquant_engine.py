"""End-to-end Python test suite for SynOP's Qwen3.5-4B Hybrid Engine & TurboQuant × PagedAttention."""

from __future__ import annotations

import math
import torch
import torch.nn.functional as F

import synop
from synop import qwen35 as q35


def _cos_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb + 1e-12)


def test_layer1_qwen35_ops_exact_math_parity() -> None:
    torch.manual_seed(42)

    # 1. Zero-Centered RMSNorm: x * rsqrt(mean(x^2) + eps) * (1.0 + weight)
    x_pt = torch.randn(2, 5, 64)
    w_pt = torch.randn(64) * 0.1
    ref_zc = x_pt * torch.rsqrt(x_pt.pow(2).mean(-1, keepdim=True) + 1e-6) * (1.0 + w_pt)
    out_zc = q35.qwen35_rmsnorm_zero_centered(
        synop.from_dlpack(x_pt), synop.from_dlpack(w_pt), 1e-6
    )
    err_zc = (torch.from_dlpack(out_zc) - ref_zc).abs().max().item()
    assert err_zc < 1e-5, f"zero-centered rmsnorm err={err_zc}"

    # 2. Gated RMSNorm (standard weight * silu(gate))
    g_pt = torch.randn(2, 5, 64)
    ref_gn = (
        x_pt * torch.rsqrt(x_pt.pow(2).mean(-1, keepdim=True) + 1e-6) * w_pt
    ) * F.silu(g_pt)
    out_gn = q35.qwen35_rmsnorm_gated(
        synop.from_dlpack(x_pt),
        synop.from_dlpack(g_pt),
        synop.from_dlpack(w_pt),
        1e-6,
    )
    err_gn = (torch.from_dlpack(out_gn) - ref_gn).abs().max().item()
    assert err_gn < 1e-5, f"gated rmsnorm err={err_gn}"

    # 3. Partial Interleaved MRoPE (passthrough tail D >= rotary_dim must be bit-exact)
    q_pt = torch.randn(1, 4, 6, 32)
    k_pt = torch.randn(1, 2, 6, 32)
    pos_pt = torch.arange(6, dtype=torch.int32).view(1, 1, 6).expand(3, 1, 6).contiguous()
    q_rot, k_rot = q35.qwen35_partial_mrope(
        synop.from_dlpack(q_pt),
        synop.from_dlpack(k_pt),
        synop.from_dlpack(pos_pt),
        rotary_dim=8,
        rope_theta=10_000_000.0,
        mrope_section=(2, 1, 1),
    )
    q_rot_pt = torch.from_dlpack(q_rot)
    k_rot_pt = torch.from_dlpack(k_rot)
    assert torch.equal(q_rot_pt[..., 8:], q_pt[..., 8:]), "partial MRoPE tail must be bit-exact"
    assert torch.equal(k_rot_pt[..., 8:], k_pt[..., 8:]), "partial MRoPE tail must be bit-exact"

    # 4. Causal Conv1d + SiLU equivalence vs PyTorch F.conv1d + F.silu
    x_c = torch.randn(2, 16, 7)
    w_c = torch.randn(16, 4)
    st_c = torch.zeros(2, 16, 3)
    ref_conv = F.silu(F.conv1d(F.pad(x_c, (3, 0)), w_c.unsqueeze(1), groups=16))
    st_syn = synop.from_dlpack(st_c.clone())
    out_conv = q35.qwen35_causal_conv1d_silu(
        synop.from_dlpack(x_c), synop.from_dlpack(w_c), st_syn
    )
    err_conv = (torch.from_dlpack(out_conv) - ref_conv).abs().max().item()
    assert err_conv < 1e-5, f"causal conv1d+silu err={err_conv}"


def test_layer1_turboquant_paged_attention_python() -> None:
    torch.manual_seed(123)
    num_blocks, block_size, h_q, h_kv, head_dim = 16, 8, 16, 4, 256
    ctx_len = 64

    bufs = q35.turboquant_allocate_kv(
        num_blocks, block_size, h_kv, head_dim, bits_k=3, bits_v=3, enable_qjl_k=True, layer_idx=3
    )
    assert 4.30 < bufs["compression_ratio_vs_bf16"] < 4.40

    k_all = torch.randn(ctx_len, h_kv, head_dim)
    v_all = torch.randn(ctx_len, h_kv, head_dim)
    # Non-contiguous shuffled physical page assignment
    perm_pages = [11, 2, 14, 5, 0, 9, 7, 13]
    slots = [perm_pages[p // block_size] * block_size + (p % block_size) for p in range(ctx_len)]
    slot_t = synop.from_dlpack(torch.tensor(slots, dtype=torch.int32))

    q35.turboquant_paged_kv_scatter(
        synop.from_dlpack(k_all),
        synop.from_dlpack(v_all),
        slot_t,
        bufs["k_packed"],
        bufs["v_packed"],
        bufs["k_norms"],
        bufs["v_norms"],
        k_qjl_signs=bufs["k_qjl_signs"],
        k_qjl_gammas=bufs["k_qjl_gammas"],
        bits_k=3,
        bits_v=3,
        enable_qjl_k=True,
        layer_idx=3,
    )

    q_dec = torch.randn(1, h_q, head_dim)
    bt_t = synop.from_dlpack(torch.tensor([perm_pages], dtype=torch.int32))
    cl_t = synop.from_dlpack(torch.tensor([ctx_len], dtype=torch.int32))
    out_tq, _ = q35.turboquant_paged_attention_splitk(
        synop.from_dlpack(q_dec),
        bufs["k_packed"],
        bufs["v_packed"],
        bufs["k_norms"],
        bufs["v_norms"],
        bt_t,
        cl_t,
        k_qjl_signs=bufs["k_qjl_signs"],
        k_qjl_gammas=bufs["k_qjl_gammas"],
        bits_k=3,
        bits_v=3,
        enable_qjl_k=True,
        layer_idx=3,
        num_splits=4,
    )

    # Exact PyTorch SDPA reference
    k_rep = k_all.permute(1, 0, 2).repeat_interleave(h_q // h_kv, dim=0).unsqueeze(0)
    v_rep = v_all.permute(1, 0, 2).repeat_interleave(h_q // h_kv, dim=0).unsqueeze(0)
    ref = F.scaled_dot_product_attention(q_dec.unsqueeze(2), k_rep, v_rep).squeeze(2)
    cos = _cos_sim(torch.from_dlpack(out_tq).reshape(-1).tolist(), ref.reshape(-1).tolist())
    assert cos > 0.96, f"TurboQuant 3-bit+QJL PagedAttention cos={cos}"


def test_qwen35_engine_end_to_end_and_mtp_lossless() -> None:
    prompt = [3, 14, 15, 92, 65, 35]
    eng_f32 = q35.Qwen35Engine.new_random(
        preset="tiny", kv_mode="f32_paged", num_blocks=32, block_size=4, enable_mtp=False, seed=314
    )
    eng_tq3 = q35.Qwen35Engine.new_random(
        preset="tiny", kv_mode="tq3_qjl", num_blocks=32, block_size=4, enable_mtp=False, seed=314
    )
    eng_mtp = q35.Qwen35Engine.new_random(
        preset="tiny", kv_mode="tq3_qjl", num_blocks=32, block_size=4, enable_mtp=True, seed=314
    )

    cfg_sum = eng_tq3.config_summary()
    assert cfg_sum["num_hidden_layers"] == 4
    assert cfg_sum["num_full_attention_layers"] == 1
    assert cfg_sum["num_linear_attention_layers"] == 3
    assert cfg_sum["has_vision"] is True
    assert cfg_sum["has_mtp"] is True

    toks_tq3, tel_tq3 = eng_tq3.generate(1, prompt, max_new_tokens=8, temperature=0.0, eos_token_ids=[])
    toks_mtp, tel_mtp = eng_mtp.generate(1, prompt, max_new_tokens=8, temperature=0.0, eos_token_ids=[], use_mtp=True)
    assert toks_tq3 == toks_mtp, f"MTP must be lossless: {toks_tq3} != {toks_mtp}"
    assert tel_mtp["mtp_drafted"] > 0
    assert tel_tq3["kv_compression_ratio"] > 3.0

    # Compare prefill + 2 decode steps F32 vs TurboQuant 3-bit+QJL logits
    eng_f32.prefill(7, prompt)
    eng_tq3.prefill(7, prompt)
    l_f32 = torch.from_dlpack(eng_f32.decode_step_batch([7], [toks_tq3[0]])).reshape(-1).tolist()
    l_tq3 = torch.from_dlpack(eng_tq3.decode_step_batch([7], [toks_tq3[0]])).reshape(-1).tolist()
    cos = _cos_sim(l_f32, l_tq3)
    assert cos > 0.99, f"Engine F32 vs TQ3+QJL logit cos={cos}"
    eng_f32.free_sequence(7)
    eng_tq3.free_sequence(7)
    assert eng_tq3.memory_stats()["active_sequences"] == 1  # seq 1 still alive


if __name__ == "__main__":
    test_layer1_qwen35_ops_exact_math_parity()
    test_layer1_turboquant_paged_attention_python()
    test_qwen35_engine_end_to_end_and_mtp_lossless()
    print("ALL PYTHON QWEN3.5 + TURBOQUANT ENGINE TESTS PASSED!")
