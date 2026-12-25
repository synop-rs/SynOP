"""Live GPU Verification & Benchmark Suite for SynOP Qwen3.5-4B × TurboQuant × PagedAttention.

Runs on live CUDA hardware (e.g., RTX 5060 Ti 16 GiB, SM120, CUDA 13.0) against official
HuggingFace `transformers` `Qwen3_5ForConditionalGeneration`:
  Stage A: Exact numerical parity on tiny hybrid model (CUDA kernels, Text Prefill, Multi-Step
           Decode, Vision Encoder, and TurboQuant Split-K PagedAttention).
  Stage B: Real `Qwen/Qwen3.5-4B` (738 tensors, BF16) verification & full KV-mode benchmark
           (`f32_paged`, `int8_paged`, `fp8_paged`, `tq2_qjl`, `tq3_fast`, `tq3_qjl`,
           `tq4_fast`, `tq4_qjl`) + real trained 1-step MTP speculative decoding acceptance test.
"""

from __future__ import annotations

import argparse
import gc
import math
import time
import torch
import torch.nn.functional as F

import synop
from synop import qwen35 as q35


def cos_sim_t(a: torch.Tensor, b: torch.Tensor) -> float:
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    return float(F.cosine_similarity(af.unsqueeze(0), bf.unsqueeze(0)).item())


def stage_a_tiny_parity(device_str: str = "cuda:0") -> None:
    from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

    print("\n" + "=" * 78)
    print(f"STAGE A: Exact Tiny Qwen3.5 Parity vs Official HF transformers ({device_str})")
    print("=" * 78)

    torch.manual_seed(2026)
    cfg = Qwen3_5Config(
        text_config={
            "vocab_size": 256,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 4,
            "full_attention_interval": 4,
            "layer_types": [
                "linear_attention",
                "linear_attention",
                "linear_attention",
                "full_attention",
            ],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "attn_output_gate": True,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
            "linear_conv_kernel_dim": 4,
            "rms_norm_eps": 1e-6,
            "rope_parameters": {
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_section": [2, 1, 1],
                "mrope_interleaved": True,
                "rope_type": "default",
            },
            "max_position_embeddings": 4096,
            "tie_word_embeddings": True,
        },
        vision_config={
            "depth": 2,
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_heads": 4,
            "in_channels": 3,
            "patch_size": 4,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 16,
            "out_hidden_size": 128,
        },
    )
    hf_model = Qwen3_5ForConditionalGeneration(cfg).eval().to(device_str)

    # 1. Text Prefill + 4-step Autoregressive Decode Exact Parity (F32Paged)
    eng = q35.Qwen35Engine.from_transformers(
        hf_model,
        kv_mode="f32_paged",
        num_blocks=64,
        block_size=4,
        weight_dtype="float32",
        device=device_str,
    )
    prompt = [5, 17, 42, 88, 12, 63, 7, 99]
    next_steps = [11, 22, 33, 44]
    full_ids = torch.tensor([prompt + next_steps], dtype=torch.long, device=device_str)

    with torch.no_grad():
        hf_all = hf_model(input_ids=full_ids).logits[0]  # [12, 256]

    syn_pre = torch.from_dlpack(eng.prefill(1, prompt))
    hf_pre = hf_all[len(prompt) - 1]
    pre_err = (syn_pre - hf_pre).abs().max().item()
    pre_cos = cos_sim_t(syn_pre, hf_pre)
    print(f"[A1] Text Prefill vs HF       : max_err={pre_err:.3e}, cos={pre_cos:.7f}")
    assert pre_err < 1e-3 and pre_cos > 0.99999, f"Prefill parity failed: err={pre_err}, cos={pre_cos}"

    for idx, tok in enumerate(next_steps):
        syn_dec = torch.from_dlpack(eng.decode_step_batch([1], [tok]))[0]
        hf_dec = hf_all[len(prompt) + idx]
        d_err = (syn_dec - hf_dec).abs().max().item()
        d_cos = cos_sim_t(syn_dec, hf_dec)
        print(f"[A2] Decode Step {idx+1} vs HF      : max_err={d_err:.3e}, cos={d_cos:.7f}")
        assert d_err < 1e-3 and d_cos > 0.99999, f"Decode step {idx+1} failed: err={d_err}, cos={d_cos}"

    # 2. Vision Encoder Parity vs HF `hf_model.model.visual`
    grid = torch.tensor([[1, 4, 4]], dtype=torch.long, device=device_str)
    patch_dim = 3 * 2 * 4 * 4
    pv = torch.randn(16, patch_dim, dtype=torch.float32, device=device_str)
    with torch.no_grad():
        hf_vis_out = hf_model.model.visual(pv, grid_thw=grid)
        hf_vis = hf_vis_out.pooler_output if hasattr(hf_vis_out, "pooler_output") else hf_vis_out
    syn_vis = torch.from_dlpack(eng.encode_vision(synop.from_dlpack(pv), [(1, 4, 4)]))
    vis_err = (syn_vis - hf_vis).abs().max().item()
    vis_cos = cos_sim_t(syn_vis, hf_vis)
    print(f"[A3] Vision Encoder vs HF     : max_err={vis_err:.3e}, cos={vis_cos:.7f}")
    assert vis_err < 1e-3 and vis_cos > 0.99999, f"Vision parity failed: err={vis_err}, cos={vis_cos}"

    # 3. CUDA NVRTC TurboQuant Split-K Kernel Parity vs Exact PyTorch SDPA (`head_dim=256`)
    num_blocks, block_size, h_q, h_kv, head_dim = 32, 16, 16, 4, 256
    ctx_len = 256
    k_all = torch.randn(ctx_len, h_kv, head_dim, device=device_str)
    v_all = torch.randn(ctx_len, h_kv, head_dim, device=device_str)
    q_dec = torch.randn(1, h_q, head_dim, device=device_str)
    perm_pages = list(reversed(range(ctx_len // block_size)))
    slots = [perm_pages[p // block_size] * block_size + (p % block_size) for p in range(ctx_len)]
    slot_t = synop.from_dlpack(torch.tensor(slots, dtype=torch.int32, device=device_str))
    bt_t = synop.from_dlpack(torch.tensor([perm_pages], dtype=torch.int32, device=device_str))
    cl_t = synop.from_dlpack(torch.tensor([ctx_len], dtype=torch.int32, device=device_str))

    k_rep = k_all.permute(1, 0, 2).repeat_interleave(h_q // h_kv, dim=0).unsqueeze(0)
    v_rep = v_all.permute(1, 0, 2).repeat_interleave(h_q // h_kv, dim=0).unsqueeze(0)
    ref = F.scaled_dot_product_attention(q_dec.unsqueeze(2), k_rep, v_rep).squeeze(2)

    for label, bk, bv, qjl in [
        ("CUDA TQ 2-bit+QJL", 2, 2, True),
        ("CUDA TQ 3-bit-fast", 3, 3, False),
        ("CUDA TQ 3-bit+QJL", 3, 3, True),
        ("CUDA TQ 4-bit+QJL", 4, 4, True),
    ]:
        bufs = q35.turboquant_allocate_kv(
            num_blocks, block_size, h_kv, head_dim,
            bits_k=bk, bits_v=bv, enable_qjl_k=qjl, layer_idx=3, device=device_str
        )
        q35.turboquant_paged_kv_scatter(
            synop.from_dlpack(k_all), synop.from_dlpack(v_all), slot_t,
            bufs["k_packed"], bufs["v_packed"], bufs["k_norms"], bufs["v_norms"],
            k_qjl_signs=bufs["k_qjl_signs"], k_qjl_gammas=bufs["k_qjl_gammas"],
            bits_k=bk, bits_v=bv, enable_qjl_k=qjl, layer_idx=3,
        )
        out_tq, _ = q35.turboquant_paged_attention_splitk(
            synop.from_dlpack(q_dec),
            bufs["k_packed"], bufs["v_packed"], bufs["k_norms"], bufs["v_norms"],
            bt_t, cl_t,
            k_qjl_signs=bufs["k_qjl_signs"], k_qjl_gammas=bufs["k_qjl_gammas"],
            bits_k=bk, bits_v=bv, enable_qjl_k=qjl, layer_idx=3, num_splits=4,
        )
        torch.cuda.synchronize()
        c = cos_sim_t(torch.from_dlpack(out_tq), ref)
        print(f"[A4] {label:18s} (D=256, ctx=256, SplitK=4): cos={c:.5f}, ratio={bufs['compression_ratio_vs_bf16']:.2f}x")
        assert c > 0.90, f"{label} cosine sim too low: {c}"

    del hf_model, eng
    gc.collect()
    torch.cuda.empty_cache()
    print(">>> STAGE A PASSED 100%!")


def stage_b_real_qwen35_4b(model_dir: str, synop_dev: str = "cuda:0", hf_dev: str = "cuda:1") -> None:
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration

    print("\n" + "=" * 78)
    print(f"STAGE B: REAL Qwen/Qwen3.5-4B (738 tensors, BF16) Parity & TurboQuant Benchmark")
    print(f"         SynOP={synop_dev} | Official HF={hf_dev} | Dir={model_dir}")
    print("=" * 78)

    tok = AutoTokenizer.from_pretrained(model_dir)
    prompt_text = (
        "Explain how PagedAttention and TurboQuant vector quantization reduce KV-cache "
        "memory bandwidth during large language model autoregressive decoding in 3 concise sentences:"
    )
    prompt_ids = tok.encode(prompt_text, add_special_tokens=True)
    print(f"Prompt tokens ({len(prompt_ids)}): {prompt_text}")

    # 1. Load Official HF Qwen/Qwen3.5-4B on cuda:1 (BF16) as ground truth
    t0 = time.time()
    hf_model = Qwen3_5ForConditionalGeneration.from_pretrained(
        model_dir, dtype=torch.bfloat16
    ).eval().to(hf_dev)
    torch.cuda.synchronize()
    print(f"[B0] Official HF Qwen3.5-4B loaded on {hf_dev} in {time.time()-t0:.2f}s")

    gen_len = 24
    with torch.no_grad():
        hf_in = torch.tensor([prompt_ids], dtype=torch.long, device=hf_dev)
        hf_pre_logits = hf_model(input_ids=hf_in).logits[0, -1].float().cpu()
        t_hf = time.time()
        hf_gen = hf_model.generate(
            hf_in,
            max_new_tokens=gen_len,
            do_sample=False,
            use_cache=True,
        )[0][len(prompt_ids):].tolist()
        torch.cuda.synchronize()
        hf_ms = (time.time() - t_hf) * 1000.0
    print(f"[B0] Official HF greedy ({gen_len} toks, {hf_ms:.1f}ms, {gen_len/(hf_ms/1000):.1f} tok/s):")
    print(f"     IDs : {hf_gen[:16]}...")
    print(f"     Text: {tok.decode(hf_gen, skip_special_tokens=True)!r}")

    # Real Vision Encoder parity on 24-layer ViT
    torch.manual_seed(7)
    grid_vis = torch.tensor([[1, 8, 8]], dtype=torch.long, device=hf_dev)
    patch_dim = 3 * 2 * 16 * 16  # 1536
    pv_cpu = torch.randn(64, patch_dim, dtype=torch.float32)
    with torch.no_grad():
        hf_vo = hf_model.model.visual(pv_cpu.to(hf_dev, dtype=torch.bfloat16), grid_thw=grid_vis)
        hf_vis_ref = (hf_vo.pooler_output if hasattr(hf_vo, "pooler_output") else hf_vo).float().cpu()

    # Free HF model or keep on cuda:1 (since cuda:0 is completely free for SynOP!)
    print(f"\n[B1] Loading SynOP Native Rust Qwen3.5-4B (BF16 + Vision + MTP) on {synop_dev}...")
    t1 = time.time()
    eng_f32 = q35.Qwen35Engine.from_hf_dir(
        model_dir,
        kv_mode="f32_paged",
        num_blocks=256,
        block_size=16,
        weight_dtype="bfloat16",
        load_vision=True,
        load_mtp=True,
        device=synop_dev,
    )
    torch.cuda.synchronize()
    print(f"[B1] SynOP Qwen3.5-4B loaded in {time.time()-t1:.2f}s | summary={eng_f32.config_summary()}")

    # Check Real Prefill Logits Parity vs HF
    syn_pre_logits = torch.from_dlpack(eng_f32.prefill(1, prompt_ids)).float().cpu()
    pre_cos = cos_sim_t(syn_pre_logits, hf_pre_logits)
    pre_top1_match = int(syn_pre_logits.argmax().item()) == int(hf_pre_logits.argmax().item())
    print(
        f"[B2] REAL 4B Prefill vs HF    : cos={pre_cos:.6f}, "
        f"top1_syn={syn_pre_logits.argmax().item()}, top1_hf={hf_pre_logits.argmax().item()}, match={pre_top1_match}"
    )

    # Check Real 24-layer Vision Encoder Parity vs HF
    pv_syn = synop.from_dlpack(pv_cpu.to(synop_dev))
    syn_vis_out = torch.from_dlpack(eng_f32.encode_vision(pv_syn, [(1, 8, 8)])).float().cpu()
    vis_cos = cos_sim_t(syn_vis_out, hf_vis_ref)
    print(f"[B3] REAL 4B 24L Vision vs HF : shape={tuple(syn_vis_out.shape)}, cos={vis_cos:.6f}")

    # Greedy generation F32Paged vs HF + Real Trained 1-Step MTP Speculative Decoding!
    eng_f32.free_sequence(1)
    syn_f32_toks, tel_f32 = eng_f32.generate(1, prompt_ids, max_new_tokens=gen_len, temperature=0.0, use_mtp=False)
    f32_match_hf = sum(a == b for a, b in zip(syn_f32_toks, hf_gen))
    print(f"[B4] SynOP F32Paged greedy    : match_vs_hf={f32_match_hf}/{len(hf_gen)}, dec={tel_f32['decode_tok_s']:.1f} tok/s")
    print(f"     Text: {tok.decode(syn_f32_toks, skip_special_tokens=True)!r}")

    eng_f32.free_sequence(1)
    syn_mtp_toks, tel_mtp = eng_f32.generate(2, prompt_ids, max_new_tokens=gen_len, temperature=0.0, use_mtp=True)
    print(
        f"[B5] REAL 4B MTP Speculative  : lossless_exact={syn_mtp_toks == syn_f32_toks}, "
        f"drafted={tel_mtp['mtp_drafted']}, accepted={tel_mtp['mtp_accepted']} "
        f"({tel_mtp['mtp_acceptance_rate']*100:.1f}%), dec={tel_mtp['decode_tok_s']:.1f} tok/s"
    )
    assert syn_mtp_toks == syn_f32_toks, "Real 4B MTP must be 100% lossless vs F32Paged greedy!"

    # Capture F32Paged reference logits at step 10 of decode for quality comparison
    eng_f32.free_sequence(2)
    eng_f32.prefill(10, prompt_ids)
    for t_id in hf_gen[:10]:
        f32_step10 = torch.from_dlpack(eng_f32.decode_step_batch([10], [t_id])).float().cpu()
    eng_f32.free_sequence(10)

    del eng_f32
    gc.collect()
    torch.cuda.empty_cache()

    # 2. Full KV-Mode Comparison Matrix on REAL Qwen/Qwen3.5-4B (cuda:0)
    print("\n" + "-" * 96)
    print(f"{'KV Mode':22s} | {'Comp/BF16':9s} | {'Active KV':10s} | {'Cos@10':8s} | {'Match/24':8s} | {'Prefill t/s':11s} | {'Decode t/s':10s}")
    print("-" * 96)
    modes = [
        "f32_paged",
        "int8_paged",
        "fp8_paged",
        "tq2_qjl",
        "tq3_fast",
        "tq3_qjl",
        "tq4_fast",
        "tq4_qjl",
    ]
    for mode in modes:
        eng = q35.Qwen35Engine.from_hf_dir(
            model_dir,
            kv_mode=mode,
            num_blocks=256,
            block_size=16,
            weight_dtype="bfloat16",
            load_vision=False,
            load_mtp=False,
            device=synop_dev,
        )
        # Warmup 1 step so NVRTC PTX compilation is excluded from timed benchmark
        _ = eng.prefill(999, prompt_ids[:8])
        _ = eng.decode_step_batch([999], [hf_gen[0]])
        eng.free_sequence(999)
        torch.cuda.synchronize()

        # Timed generation
        gen_toks, tel = eng.generate(1, prompt_ids, max_new_tokens=gen_len, temperature=0.0, use_mtp=False)
        torch.cuda.synchronize()
        match_f32 = sum(a == b for a, b in zip(gen_toks, syn_f32_toks))
        eng.free_sequence(1)

        # Teacher-forced step-10 logit cosine vs F32Paged
        eng.prefill(2, prompt_ids)
        for t_id in hf_gen[:10]:
            step10 = torch.from_dlpack(eng.decode_step_batch([2], [t_id])).float().cpu()
        cos10 = cos_sim_t(step10, f32_step10)
        eng.free_sequence(2)

        print(
            f"{tel['kv_mode']:22s} | {tel['kv_compression_ratio']:7.2f}x  | "
            f"{tel['kv_active_used_bytes']/1024:8.1f}KB | {cos10:8.5f} | "
            f"{match_f32:2d}/{len(syn_f32_toks):2d}    | {tel['prefill_tok_s']:11.1f} | {tel['decode_tok_s']:10.1f}"
        )
        del eng
        gc.collect()
        torch.cuda.empty_cache()
    print("-" * 96)

    # 3. Long-Context (1024 tokens) KV Memory & Decode Speed Comparison: F32Paged vs TQ3+QJL vs TQ2+QJL
    long_prompt = (prompt_ids * 40)[:1024]
    print(f"\n[B6] Long-Context Stress Test (prompt_len={len(long_prompt)}, 8 Full-Attn + 24 DeltaNet layers):")
    for mode in ["f32_paged", "fp8_paged", "tq3_qjl", "tq3_fast", "tq2_qjl"]:
        eng = q35.Qwen35Engine.from_hf_dir(
            model_dir,
            kv_mode=mode,
            num_blocks=128,
            block_size=16,
            weight_dtype="bfloat16",
            load_vision=False,
            load_mtp=False,
            device=synop_dev,
        )
        _ = eng.prefill(999, prompt_ids[:8])
        _ = eng.decode_step_batch([999], [hf_gen[0]])
        eng.free_sequence(999)
        torch.cuda.synchronize()

        toks_l, tel_l = eng.generate(1, long_prompt, max_new_tokens=16, temperature=0.0)
        torch.cuda.synchronize()
        print(
            f"     {tel_l['kv_mode']:22s} | active_kv={tel_l['kv_active_used_bytes']/1024/1024:6.2f} MiB "
            f"(BF16 equiv={tel_l['kv_bf16_equiv_used_bytes']/1024/1024:6.2f} MiB, {tel_l['kv_compression_ratio']:.2f}x) | "
            f"DeltaNet={tel_l['deltanet_state_bytes']/1024/1024:.1f} MiB | "
            f"prefill={tel_l['prefill_tok_s']:.1f} t/s | decode={tel_l['decode_tok_s']:.1f} t/s"
        )
        del eng
        gc.collect()
        torch.cuda.empty_cache()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", default="/dev/shm/qwen35_4b")
    ap.add_argument("--synop-dev", default="cuda:0")
    ap.add_argument("--hf-dev", default="cuda:1")
    ap.add_argument("--skip-b", action="store_true")
    args = ap.parse_args()

    stage_a_tiny_parity(args.synop_dev)
    if not args.skip_b:
        stage_b_real_qwen35_4b(args.model_dir, args.synop_dev, args.hf_dev)
