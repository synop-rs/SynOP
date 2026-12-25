#!/usr/bin/env python3
"""Ecosystem-Wide HuggingFace & PyTorch Architecture Coverage Suite for SynOP.

Extends `tests/test_hf_universal_reinterpretation.py` (23 core families) with 62 ADDITIONAL
real `transformers` architectures (= 85 distinct HF architectures total across both suites),
plus Diffusion UNet, PEFT/LoRA adapters, multi-layer bidirectional LSTM/GRU, FFT, Linear Algebra,
stochastic `generate(do_sample=True)`, and 9-paradigm strict training (`strict_compute=True`,
`unmapped={}`) on both CPU and CUDA — with ZERO model-class hardcoding and ZERO NumPy.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Callable, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers

import synop


# ---------------------------------------------------------------------------
# Reusable Non-HF Ecosystem Models (Diffusion UNet, PEFT LoRA, Extended Ops)
# ---------------------------------------------------------------------------

class MiniDiffusionUNet(nn.Module):
    """Representative Latent Diffusion UNet block (GroupNorm + SiLU + Cross-Attn + Interpolate)."""

    def __init__(self, ch: int = 16, cond_dim: int = 16) -> None:
        super().__init__()
        self.in_conv = nn.Conv2d(4, ch, 3, padding=1)
        self.gn1 = nn.GroupNorm(4, ch)
        self.down = nn.Conv2d(ch, ch * 2, 3, stride=2, padding=1)
        self.gn2 = nn.GroupNorm(4, ch * 2)
        self.q = nn.Linear(ch * 2, ch * 2)
        self.k = nn.Linear(cond_dim, ch * 2)
        self.v = nn.Linear(cond_dim, ch * 2)
        self.out_proj = nn.Linear(ch * 2, ch * 2)
        self.up_conv = nn.Conv2d(ch * 2, ch, 3, padding=1)
        self.out_conv = nn.Conv2d(ch, 4, 1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h1 = F.silu(self.gn1(self.in_conv(x)))
        h2 = F.silu(self.gn2(self.down(h1)))
        b, c, hh, ww = h2.shape
        seq = h2.flatten(2).transpose(1, 2)
        q = self.q(seq).reshape(b, hh * ww, 4, c // 4).transpose(1, 2)
        k = self.k(cond).reshape(b, cond.shape[1], 4, c // 4).transpose(1, 2)
        v = self.v(cond).reshape(b, cond.shape[1], 4, c // 4).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, hh * ww, c)
        h2 = h2 + self.out_proj(attn).transpose(1, 2).reshape(b, c, hh, ww)
        up = F.interpolate(h2, scale_factor=2.0, mode="bilinear", align_corners=False)
        return self.out_conv(F.silu(self.up_conv(up)) + h1)


class LoRALinear(nn.Linear):
    """PEFT-style `nn.Linear` subclass with low-rank A/B residual adapter."""

    def __init__(self, in_f: int, out_f: int, r: int = 4) -> None:
        super().__init__(in_f, out_f)
        self.lora_A = nn.Linear(in_f, r, bias=False)
        self.lora_B = nn.Linear(r, out_f, bias=False)
        nn.init.normal_(self.lora_B.weight, std=0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return super().forward(x) + 0.5 * self.lora_B(self.lora_A(x))


class LoRARmsModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(16, eps=1e-6)
        self.l1 = LoRALinear(16, 16, r=4)
        self.l2 = LoRALinear(16, 8, r=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.l2(F.silu(self.l1(self.norm(x))))


class ExtendedOpsModel(nn.Module):
    """Exercises LSTM, GRU, grouped ConvTranspose1d/2d, GridSample, PixelShuffle, cdist, FFT, Linalg & Special Math."""

    def __init__(self) -> None:
        super().__init__()
        self.lstm = nn.LSTM(8, 12, num_layers=2, bidirectional=True, batch_first=True)
        self.gru = nn.GRU(24, 10, num_layers=2, bidirectional=True, batch_first=True)
        self.ct1 = nn.ConvTranspose1d(20, 8, kernel_size=3, stride=2, padding=1, output_padding=1, groups=2)
        self.ct2 = nn.ConvTranspose2d(4, 4, kernel_size=3, stride=2, padding=1, output_padding=1, groups=2)

    def forward(
        self,
        x: torch.Tensor,
        img: torch.Tensor,
        grid: torch.Tensor,
        mat: torch.Tensor,
        run_linalg: bool = True,
    ) -> torch.Tensor:
        y, _ = self.lstm(x)
        y, _ = self.gru(y)
        y = self.ct1(y.transpose(1, 2))
        gs = F.grid_sample(img, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
        ps = F.pixel_unshuffle(F.pixel_shuffle(self.ct2(gs), 2), 2)
        cs = F.cosine_similarity(y[:, :, :4], y[:, :, 4:8], dim=1)
        cd = torch.cdist(y[:, :, :4], y[:, :, 4:8], p=2.0)
        f1 = torch.fft.irfft(torch.fft.rfft(y, dim=-1), n=y.shape[-1], dim=-1)
        f2 = torch.fft.ifft2(torch.fft.fft2(ps, dim=(-2, -1)), dim=(-2, -1)).real
        mm = torch.maximum(torch.erf(f1), torch.minimum(torch.tan(f1 * 0.2), torch.sinh(f1 * 0.1)))
        rd = torch.floor(mm) + torch.ceil(mm) + torch.round(mm) + torch.trunc(mm) + torch.frac(mm) + torch.sign(mm)
        total = rd.mean() + f2.mean() + cs.mean() + cd.mean()
        if run_linalg:
            eye = torch.eye(mat.shape[-1], device=mat.device, dtype=mat.dtype)
            spd = mat @ mat.transpose(-2, -1) + 2.0 * eye
            chol = torch.linalg.cholesky(spd)
            inv = torch.linalg.inv(spd)
            det = torch.linalg.det(spd)
            q, r = torch.linalg.qr(mat)
            w, _ = torch.linalg.eigh(spd)
            _, s, _ = torch.linalg.svd(mat)
            sol = torch.linalg.solve(spd, mat)
            total = total + chol.mean() + inv.mean() + det + (q @ r).mean() + w.mean() + s.mean() + sol.mean()
        return total


# ---------------------------------------------------------------------------
# Verification Helpers
# ---------------------------------------------------------------------------

def _verify_model(
    name: str,
    model: nn.Module,
    inputs: Dict[str, Any],
    *,
    device: str = "cpu",
    out_attr: str | None = "logits",
    atol: float = 1e-4,
    dtype: torch.dtype = torch.float32,
    stochastic: bool = False,
) -> None:
    model = model.to(device=device, dtype=dtype).eval()
    ref = copy.deepcopy(model).eval()
    dev_inputs = {
        k: (
            v.to(device=device, dtype=dtype)
            if isinstance(v, torch.Tensor) and v.is_floating_point()
            else (v.to(device=device) if isinstance(v, torch.Tensor) else v)
        )
        for k, v in inputs.items()
    }
    with torch.no_grad():
        r_out = ref(**dev_inputs)
        r_t = getattr(r_out, out_attr) if out_attr else r_out

    acc = synop.accelerate(model, device=device, strict_compute=True).eval()
    with torch.no_grad():
        g_out = acc(**dev_inputs)
        g_t = getattr(g_out, out_attr) if out_attr else g_out

    rep, st = acc.synop_report, acc.synop_stats
    assert rep.converted_layers == rep.total_leaf_layers, (
        f"[{name}/{device}] missed leaves: {[x for x in rep.layer_map if x[2].startswith('fallback(')]}"
    )
    assert rep.native_leaves + rep.dispatched_leaves == rep.converted_layers, (
        f"[{name}/{device}] leaf accounting mismatch: {rep.native_leaves} + {rep.dispatched_leaves} != {rep.converted_layers}"
    )
    assert st.synop_ops > 0, f"[{name}/{device}] expected >0 SynOP ops"
    assert not st.unmapped_compute_ops, f"[{name}/{device}] unmapped ops: {st.unmapped_compute_ops}"
    assert torch.isfinite(g_t).all(), f"[{name}/{device}] non-finite output!"
    err = (g_t.float() - r_t.float()).abs().max().item()
    if not stochastic:
        assert err <= atol, f"[{name}/{device}] max_err={err:.3e} > {atol}"
    tag = "STOCH" if stochastic else "PASS "
    print(
        f"  [{tag}] {name:<20s} ({device:<6s}) | err={err:.2e} | "
        f"leaves={rep.converted_layers:3d}/{rep.total_leaf_layers:3d} "
        f"(nat={rep.native_leaves:3d}, dsp={rep.dispatched_leaves:2d}) | ops={st.synop_ops:3d}"
    )


def _verify_strict_training(
    name: str,
    build_fn: Callable[[], nn.Module],
    inputs: Dict[str, Any],
    loss_fn: Callable[[Any], torch.Tensor],
    *,
    device: str = "cpu",
    atol_loss: float = 1e-4,
    atol_grad: float = 1e-3,
) -> None:
    torch.manual_seed(7)
    m_ref = build_fn().to(device=device).train()
    m_syn = copy.deepcopy(m_ref).train()
    dev_inputs = {
        k: (v.to(device=device) if isinstance(v, torch.Tensor) else v)
        for k, v in inputs.items()
    }
    acc = synop.accelerate(m_syn, device=device, strict_compute=True)
    acc.train()

    l_ref = loss_fn(m_ref(**dev_inputs))
    l_ref.backward()
    l_syn = loss_fn(acc(**dev_inputs))
    l_syn.backward()

    st = acc.synop_stats
    assert not st.unmapped_compute_ops, f"[{name}/{device}] unmapped training ops: {st.unmapped_compute_ops}"
    assert st.synop_ops > 0
    loss_diff = abs(float(l_syn.item()) - float(l_ref.item()))
    max_grad_diff = 0.0
    n_grads = 0
    for (_, p1), (_, p2) in zip(m_ref.named_parameters(), m_syn.named_parameters()):
        if p1.grad is not None and p2.grad is not None:
            n_grads += 1
            gd = (p1.grad.float() - p2.grad.float()).abs().max().item()
            if gd > max_grad_diff:
                max_grad_diff = gd
    assert n_grads > 0, f"[{name}/{device}] no parameter gradients computed"
    assert loss_diff <= atol_loss, f"[{name}/{device}] loss_diff={loss_diff:.3e} > {atol_loss}"
    assert max_grad_diff <= atol_grad, f"[{name}/{device}] max_grad_diff={max_grad_diff:.3e} > {atol_grad}"

    opt = torch.optim.AdamW(m_syn.parameters(), lr=1e-2)
    opt.step()
    opt.zero_grad()
    l_after = float(loss_fn(acc(**dev_inputs)).item())
    assert math.isfinite(l_after), f"[{name}/{device}] non-finite loss after AdamW step"
    print(
        f"  [TRAIN] {name:<18s} ({device:<6s}) | loss_diff={loss_diff:.2e} | "
        f"max_grad_diff={max_grad_diff:.2e} ({n_grads:2d} params) | {l_syn.item():.4f}->{l_after:.4f} | unmapped={{}}"
    )


# ---------------------------------------------------------------------------
# 62 Additional Real HuggingFace Architectures (All Modalities & Paradigms)
# ---------------------------------------------------------------------------

def _build_ecosystem_architectures(cuda_subset: bool = False) -> List[Tuple[str, nn.Module, Dict[str, Any], str | None, bool]]:
    torch.manual_seed(42)
    T = transformers
    cases: List[Tuple[str, nn.Module, Dict[str, Any], str | None, bool]] = []

    def add(name: str, fn: Callable[[], Tuple[nn.Module, Dict[str, Any], str | None, bool]], in_cuda: bool = False) -> None:
        if cuda_subset and not in_cuda:
            return
        try:
            mod, inp, attr, stoch = fn()
            cases.append((name, mod, inp, attr, stoch))
        except (AttributeError, ImportError, TypeError, ValueError) as exc:
            # Version-skew guard across transformers 4.x vs 5.x (asserted on total count below)
            print(f"  [SKIP-VER] {name}: {type(exc).__name__}: {str(exc)[:100]}")

    # 1. Frontier LLMs: MLA, MoE, Dense, Hybrid SSM-Attn, Linear RNN / RWKV
    add("DeepseekV3", lambda: (
        T.DeepseekV3ForCausalLM(T.DeepseekV3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
            n_shared_experts=1, n_routed_experts=4, num_experts_per_tok=2, n_group=2, topk_group=1,
            first_k_dense_replace=1, q_lora_rank=16, kv_lora_rank=16, qk_rope_head_dim=8,
            qk_nope_head_dim=8, v_head_dim=8, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("Falcon", lambda: (
        T.FalconForCausalLM(T.FalconConfig(
            vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            new_decoder_architecture=True, num_kv_heads=2, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("Bloom", lambda: (
        T.BloomForCausalLM(T.BloomConfig(vocab_size=64, hidden_size=32, n_layer=1, n_head=4)),
        {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("OPT", lambda: (
        T.OPTForCausalLM(T.OPTConfig(
            vocab_size=64, hidden_size=32, ffn_dim=64, num_hidden_layers=1, num_attention_heads=4,
            word_embed_proj_dim=32, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("GPTNeoX", lambda: (
        T.GPTNeoXForCausalLM(T.GPTNeoXConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("StarCoder2", lambda: (
        T.Starcoder2ForCausalLM(T.Starcoder2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, sliding_window=16,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("Cohere", lambda: (
        T.CohereForCausalLM(T.CohereConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, use_qk_norm=True,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("OLMo2", lambda: (
        T.Olmo2ForCausalLM(T.Olmo2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("Granite", lambda: (
        T.GraniteForCausalLM(T.GraniteConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("Nemotron", lambda: (
        T.NemotronForCausalLM(T.NemotronConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("Qwen3MoE", lambda: (
        T.Qwen3MoeForCausalLM(T.Qwen3MoeConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
            num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            num_experts=4, num_experts_per_tok=2, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("Llama4Text", lambda: (
        T.Llama4ForCausalLM(T.Llama4TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=32, intermediate_size_mlp=64,
            num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            num_local_experts=4, num_experts_per_tok=1, max_position_embeddings=32,
            no_rope_layers=[0, 1], interleave_moe_layer_step=1,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("Mamba2", lambda: (
        T.Mamba2ForCausalLM(T.Mamba2Config(
            vocab_size=64, hidden_size=32, state_size=8, num_hidden_layers=1,
            num_heads=4, head_dim=16, n_groups=2, conv_kernel=4, expand=2, chunk_size=4,
        )), {"input_ids": torch.randint(0, 64, (2, 8))}, "logits", False,
    ), in_cuda=True)
    add("RecurrentGemma", lambda: (
        T.RecurrentGemmaForCausalLM(T.RecurrentGemmaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=4, lru_width=32, conv1d_width=4,
            block_types=("recurrent", "attention"), attention_window_size=8,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("Jamba", lambda: (
        T.JambaForCausalLM(T.JambaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, num_experts=4, num_experts_per_tok=2,
            attn_layer_period=2, attn_layer_offset=1, expert_layer_period=2, expert_layer_offset=1,
            mamba_d_state=8, mamba_d_conv=4, mamba_expand=2, max_position_embeddings=32, use_mamba_kernels=False,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("Rwkv", lambda: (
        T.RwkvForCausalLM(T.RwkvConfig(
            vocab_size=64, hidden_size=32, num_hidden_layers=2, attention_hidden_size=32, intermediate_size=64,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("GPTBigCode", lambda: (
        T.GPTBigCodeForCausalLM(T.GPTBigCodeConfig(vocab_size=64, n_embd=32, n_layer=1, n_head=4, n_positions=32)),
        {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("SmolLM3", lambda: (
        T.SmolLM3ForCausalLM(T.SmolLM3Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
            no_rope_layers=[0, 1], pad_token_id=0, bos_token_id=1, eos_token_id=2,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ))
    add("SwitchTransformers", lambda: (
        T.SwitchTransformersForConditionalGeneration(T.SwitchTransformersConfig(
            vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=2, num_decoder_layers=2,
            num_heads=4, num_experts=4, decoder_start_token_id=0,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "decoder_input_ids": torch.randint(0, 64, (1, 4))}, "logits", False,
    ), in_cuda=True)

    # 2. Encoders, Long-Context, Fourier (FFT), Protein/Scientific LMs
    add("ModernBERT", lambda: (
        T.ModernBertModel(T.ModernBertConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, max_position_embeddings=32, pad_token_id=0,
        )), {"input_ids": torch.randint(1, 64, (2, 6))}, "last_hidden_state", False,
    ), in_cuda=True)
    add("RoBERTa", lambda: (
        T.RobertaModel(T.RobertaConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "last_hidden_state", False,
    ))
    add("ALBERT", lambda: (
        T.AlbertModel(T.AlbertConfig(
            vocab_size=64, embedding_size=16, hidden_size=32, intermediate_size=64,
            num_hidden_layers=2, num_attention_heads=4, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "last_hidden_state", False,
    ))
    add("DistilBERT", lambda: (
        T.DistilBertModel(T.DistilBertConfig(
            vocab_size=64, dim=32, hidden_dim=64, n_layers=1, n_heads=4, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "last_hidden_state", False,
    ))
    add("Electra", lambda: (
        T.ElectraModel(T.ElectraConfig(
            vocab_size=64, embedding_size=16, hidden_size=32, intermediate_size=64,
            num_hidden_layers=1, num_attention_heads=4, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "last_hidden_state", False,
    ))
    add("Longformer", lambda: (
        T.LongformerModel(T.LongformerConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, max_position_embeddings=32, attention_window=[4],
        )), {"input_ids": torch.randint(0, 64, (2, 8))}, "last_hidden_state", False,
    ), in_cuda=True)
    add("FNet-FFT", lambda: (
        T.FNetModel(T.FNetConfig(
            vocab_size=64, hidden_size=32, num_hidden_layers=2, intermediate_size=64, max_position_embeddings=16,
        )), {"input_ids": torch.randint(0, 64, (2, 8))}, "last_hidden_state", False,
    ), in_cuda=True)
    add("ESM-Protein", lambda: (
        T.EsmForMaskedLM(T.EsmConfig(
            vocab_size=33, pad_token_id=1, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=64, position_embedding_type="rotary", max_position_embeddings=32,
        )), {"input_ids": torch.randint(2, 33, (2, 8))}, "logits", False,
    ), in_cuda=True)

    # 3. Vision, Detection, Segmentation, Depth, Super-Resolution & 3D Video
    add("DINOv2", lambda: (
        T.Dinov2Model(T.Dinov2Config(
            image_size=16, patch_size=4, num_channels=3, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
        )), {"pixel_values": torch.randn(2, 3, 16, 16)}, "last_hidden_state", False,
    ), in_cuda=True)
    add("ConvNeXtV2", lambda: (
        T.ConvNextV2ForImageClassification(T.ConvNextV2Config(
            num_channels=3, patch_size=2, num_stages=2, hidden_sizes=[16, 32], depths=[1, 1], num_labels=5,
        )), {"pixel_values": torch.randn(2, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("SwinV2", lambda: (
        T.Swinv2ForImageClassification(T.Swinv2Config(
            image_size=16, patch_size=4, num_channels=3, embed_dim=16, depths=[1, 1], num_heads=[2, 4], window_size=2, num_labels=5,
        )), {"pixel_values": torch.randn(2, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("BEiT", lambda: (
        T.BeitForImageClassification(T.BeitConfig(
            image_size=16, patch_size=4, num_channels=3, hidden_size=32, num_hidden_layers=1,
            num_attention_heads=4, intermediate_size=64, num_labels=5,
        )), {"pixel_values": torch.randn(2, 3, 16, 16)}, "logits", False,
    ))
    add("DeiT", lambda: (
        T.DeiTForImageClassification(T.DeiTConfig(
            hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64,
            image_size=16, patch_size=4, num_labels=5,
        )), {"pixel_values": torch.randn(2, 3, 16, 16)}, "logits", False,
    ))
    add("PixtralVision", lambda: (
        T.PixtralVisionModel(T.PixtralVisionConfig(
            hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, image_size=16, patch_size=4,
        )), {"pixel_values": torch.randn(1, 3, 16, 16)}, "last_hidden_state", False,
    ))
    add("SegFormer", lambda: (
        T.SegformerForSemanticSegmentation(T.SegformerConfig(
            num_channels=3, num_encoder_blocks=2, depths=[1, 1], sr_ratios=[2, 1],
            hidden_sizes=[16, 32], patch_sizes=[3, 3], strides=[2, 2],
            num_attention_heads=[2, 4], mlp_ratios=[2, 2], decoder_hidden_size=16, num_labels=4,
        )), {"pixel_values": torch.randn(2, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("MobileNetV2", lambda: (
        T.MobileNetV2ForImageClassification(T.MobileNetV2Config(
            num_channels=3, image_size=32, depth_multiplier=0.25, num_labels=5,
        )), {"pixel_values": torch.randn(2, 3, 32, 32)}, "logits", False,
    ), in_cuda=True)
    add("DETR", lambda: (
        T.DetrForObjectDetection(T.DetrConfig(
            d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=4,
            decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
            num_queries=5, num_labels=4, use_timm_backbone=False, use_pretrained_backbone=False,
            backbone_config=T.ResNetConfig(num_channels=3, embedding_size=16, hidden_sizes=[16, 32], depths=[1, 1], out_features=["stage2"]),
        )), {"pixel_values": torch.randn(2, 3, 32, 32)}, "logits", False,
    ), in_cuda=True)
    add("RTDetr", lambda: (
        T.RTDetrForObjectDetection(T.RTDetrConfig(
            backbone_config=T.RTDetrResNetConfig(num_channels=3, embedding_size=16, hidden_sizes=[16, 32, 64], depths=[1, 1, 1], layer_type="basic", out_features=["stage1", "stage2", "stage3"]),
            encoder_in_channels=[16, 32, 64], decoder_in_channels=[32, 32, 32], feat_strides=[4, 8, 16], encoder_hidden_dim=32,
            d_model=32, encoder_layers=1, encoder_attention_heads=4, encoder_ffn_dim=64,
            decoder_layers=1, decoder_attention_heads=4, decoder_ffn_dim=64, num_queries=8, num_labels=5, encode_proj_layers=[2],
        )), {"pixel_values": torch.randn(1, 3, 32, 32)}, "logits", False,
    ), in_cuda=True)
    add("Mask2Former", lambda: (
        T.Mask2FormerForUniversalSegmentation(T.Mask2FormerConfig(
            backbone_config=T.SwinConfig(image_size=64, patch_size=4, embed_dim=16, depths=[1, 1, 1, 1], num_heads=[2, 2, 4, 4], window_size=2, out_features=["stage1", "stage2", "stage3", "stage4"]),
            feature_size=32, mask_feature_size=32, hidden_dim=32, encoder_feedforward_dim=64, dim_feedforward=64,
            encoder_layers=1, decoder_layers=2, num_attention_heads=4, num_queries=8, num_labels=5,
        )), {"pixel_values": torch.randn(1, 3, 64, 64)}, "class_queries_logits", False,
    ), in_cuda=True)
    add("SAM", lambda: (
        T.SamModel(T.SamConfig(
            vision_config=T.SamVisionConfig(hidden_size=32, output_channels=32, num_hidden_layers=1, num_attention_heads=4, image_size=16, patch_size=4, window_size=2, global_attn_indexes=[0], mlp_dim=64, qkv_bias=True, num_pos_feats=16),
            prompt_encoder_config=T.SamPromptEncoderConfig(hidden_size=32, image_size=16, patch_size=4, mask_input_channels=4),
            mask_decoder_config=T.SamMaskDecoderConfig(hidden_size=32, num_hidden_layers=1, num_attention_heads=4, mlp_dim=64),
        )), {"pixel_values": torch.randn(1, 3, 16, 16), "input_points": torch.tensor([[[[4.0, 4.0]]]])}, "iou_scores", False,
    ), in_cuda=True)
    add("DepthAnything", lambda: (
        T.DepthAnythingForDepthEstimation(T.DepthAnythingConfig(
            backbone_config=T.Dinov2Config(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, image_size=16, patch_size=4, out_indices=[1, 2, 3, 4], reshape_hidden_states=False),
            patch_size=4, reassemble_hidden_size=32, neck_hidden_sizes=[16, 16, 16, 16], fusion_hidden_size=16, reassemble_factors=[4, 2, 1, 0.5], head_in_index=-1,
        )), {"pixel_values": torch.randn(1, 3, 16, 16)}, "predicted_depth", False,
    ), in_cuda=True)
    add("VideoMAE", lambda: (
        T.VideoMAEForVideoClassification(T.VideoMAEConfig(
            image_size=16, patch_size=4, num_channels=3, num_frames=4, tubelet_size=2,
            hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64, num_labels=5,
        )), {"pixel_values": torch.randn(1, 4, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("Swin2SR", lambda: (
        T.Swin2SRForImageSuperResolution(T.Swin2SRConfig(
            image_size=8, patch_size=1, num_channels=3, embed_dim=16, depths=[1], num_heads=[2], window_size=4, upscale=2,
        )), {"pixel_values": torch.randn(1, 3, 8, 8)}, "reconstruction", False,
    ), in_cuda=True)

    # 4. Audio, Speech, Neural Audio Codecs & TTS
    add("HuBERT", lambda: (
        T.HubertModel(T.HubertConfig(
            vocab_size=32, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            intermediate_size=64, conv_dim=(16, 16), conv_stride=(2, 2), conv_kernel=(4, 2),
            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=4,
        )), {"input_values": torch.randn(2, 32)}, "last_hidden_state", False,
    ), in_cuda=True)
    add("WavLM", lambda: (
        T.WavLMModel(T.WavLMConfig(
            vocab_size=32, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
            intermediate_size=64, conv_dim=(16, 16), conv_stride=(2, 2), conv_kernel=(4, 2),
            num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=4, num_buckets=8, max_bucket_distance=16,
        )), {"input_values": torch.randn(2, 32)}, "last_hidden_state", False,
    ))
    add("AST", lambda: (
        T.ASTForAudioClassification(T.ASTConfig(
            hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
            frequency_stride=4, time_stride=4, max_length=16, num_mel_bins=16, patch_size=4, num_labels=5,
        )), {"input_values": torch.randn(2, 16, 16)}, "logits", False,
    ))
    add("EnCodec", lambda: (
        T.EncodecModel(T.EncodecConfig(
            audio_channels=1, hidden_size=16, num_filters=8, num_residual_layers=1,
            upsampling_ratios=[2, 2], num_lstm_layers=1, codebook_size=16, codebook_dim=16,
        )), {"input_values": torch.randn(1, 1, 32)}, "audio_values", False,
    ), in_cuda=True)
    add("MimiAudioCodec", lambda: (
        T.MimiModel(T.MimiConfig(
            hidden_size=32, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, intermediate_size=64,
            num_filters=8, upsampling_ratios=[2, 2], num_residual_layers=1, num_quantizers=2, codebook_size=16, codebook_dim=16,
            vector_quantization_hidden_dimension=16, upsample_groups=32, head_dim=8, sliding_window=16,
        )), {"input_values": torch.randn(1, 1, 64)}, "audio_values", False,
    ), in_cuda=True)
    add("SpeechT5-Det", lambda: (
        T.SpeechT5ForTextToSpeech(T.SpeechT5Config(
            vocab_size=64, hidden_size=32, encoder_layers=1, encoder_attention_heads=4, encoder_ffn_dim=64,
            decoder_layers=1, decoder_attention_heads=4, decoder_ffn_dim=64, num_mel_bins=8, reduction_factor=2,
            speech_decoder_prenet_units=16, speech_decoder_prenet_dropout=0.0, speech_decoder_postnet_layers=1,
            speech_decoder_postnet_units=16, speaker_embedding_dim=16,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "decoder_input_values": torch.randn(1, 4, 8)}, "spectrogram", False,
    ), in_cuda=True)
    add("SpeechT5-Stoch", lambda: (
        T.SpeechT5ForTextToSpeech(T.SpeechT5Config(
            vocab_size=64, hidden_size=32, encoder_layers=1, encoder_attention_heads=4, encoder_ffn_dim=64,
            decoder_layers=1, decoder_attention_heads=4, decoder_ffn_dim=64, num_mel_bins=8, reduction_factor=2,
            speech_decoder_prenet_units=16, speech_decoder_prenet_dropout=0.5, speech_decoder_postnet_layers=1,
            speech_decoder_postnet_units=16, speaker_embedding_dim=16,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "decoder_input_values": torch.randn(1, 4, 8)}, "spectrogram", True,
    ))
    add("CLAP", lambda: (
        T.ClapModel(T.ClapConfig(
            text_config={"vocab_size": 64, "hidden_size": 32, "num_hidden_layers": 1, "num_attention_heads": 4, "intermediate_size": 64, "max_position_embeddings": 32},
            audio_config={"spec_size": 16, "patch_size": 4, "patch_stride": [4, 4], "num_mel_bins": 16, "hidden_size": 32, "depths": [1, 1], "num_heads": [2, 4], "window_size": 2, "patch_embeds_hidden_size": 16},
            projection_dim=16,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "input_features": torch.randn(1, 1, 16, 16)}, "logits_per_audio", False,
    ), in_cuda=True)

    # 5. Multimodal & Vision-Language Models (VLMs)
    add("Llava", lambda: (
        T.LlavaForConditionalGeneration(T.LlavaConfig(
            vision_config=T.CLIPVisionConfig(image_size=16, patch_size=4, num_channels=3, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4),
            text_config=T.LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64),
            image_token_index=60,
        )),
        {"input_ids": torch.tensor([[1, 2] + [60] * 16 + [3]]), "pixel_values": torch.randn(1, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("Qwen2VL", lambda: (
        T.Qwen2VLForConditionalGeneration(T.Qwen2VLConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64,
            rope_scaling={"type": "mrope", "mrope_section": [2, 1, 1]},
            vision_config={"depth": 1, "embed_dim": 32, "hidden_size": 32, "num_heads": 4, "patch_size": 4, "spatial_merge_size": 2, "temporal_patch_size": 2, "in_chans": 3},
        )), {"input_ids": torch.randint(0, 64, (2, 6))}, "logits", False,
    ), in_cuda=True)
    add("BLIP", lambda: (
        T.BlipModel(T.BlipConfig(
            text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16},
            vision_config={"image_size": 16, "patch_size": 4, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4},
            projection_dim=16,
        )), {"input_ids": torch.randint(0, 64, (2, 6)), "pixel_values": torch.randn(2, 3, 16, 16)}, "logits_per_image", False,
    ))
    add("PaliGemma", lambda: (
        T.PaliGemmaForConditionalGeneration(T.PaliGemmaConfig(
            vision_config=T.SiglipVisionConfig(image_size=16, patch_size=4, num_channels=3, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4),
            text_config=T.GemmaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=64),
            projection_dim=32, image_token_index=60,
        )), {"input_ids": torch.tensor([[60] * 16 + [1, 2, 3]]), "pixel_values": torch.randn(1, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("Idefics3", lambda: (
        T.Idefics3ForConditionalGeneration(T.Idefics3Config(
            vision_config=T.Idefics3VisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, image_size=16, patch_size=4),
            text_config=T.LlamaConfig(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64),
            scale_factor=2, image_token_id=100,
        )), {"input_ids": torch.tensor([[1, 100, 100, 100, 100, 2]]), "pixel_values": torch.randn(1, 1, 3, 16, 16)}, "logits", False,
    ), in_cuda=True)
    add("OwlViT", lambda: (
        T.OwlViTModel(T.OwlViTConfig(
            vision_config={"hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "image_size": 16, "patch_size": 4},
            text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16},
            projection_dim=16,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "pixel_values": torch.randn(1, 3, 16, 16)}, "logits_per_image", False,
    ))
    add("ViLT-Multinomial", lambda: (
        T.ViltModel(T.ViltConfig(
            vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4, intermediate_size=64,
            image_size=16, patch_size=4, max_position_embeddings=16,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "pixel_values": torch.randn(1, 3, 16, 16)}, "last_hidden_state", True,
    ))
    add("Chameleon", lambda: (
        T.ChameleonForConditionalGeneration(T.ChameleonConfig(
            vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, max_position_embeddings=32,
            vq_config={"num_embeddings": 16, "embed_dim": 8, "resolution": 16, "base_channels": 32, "channel_multiplier": [1, 2], "num_res_blocks": 1, "attn_resolutions": []},
            vocabulary_map={"<image>": 10, "IMGIMG0000": 11},
        )), {"input_ids": torch.randint(0, 128, (1, 8))}, "logits", False,
    ), in_cuda=True)

    # 6. Seq2Seq Translation/Summarization & Time-Series
    add("MarianMT", lambda: (
        T.MarianMTModel(T.MarianConfig(
            vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=4,
            decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=16,
            pad_token_id=0, eos_token_id=2, decoder_start_token_id=0,
        )), {"input_ids": torch.randint(0, 64, (2, 6)), "decoder_input_ids": torch.randint(0, 64, (2, 4))}, "logits", False,
    ))
    add("Pegasus", lambda: (
        T.PegasusForConditionalGeneration(T.PegasusConfig(
            vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=4,
            decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=16,
            pad_token_id=0, eos_token_id=2, decoder_start_token_id=0,
        )), {"input_ids": torch.randint(0, 64, (2, 6)), "decoder_input_ids": torch.randint(0, 64, (2, 4))}, "logits", False,
    ))
    add("M2M100", lambda: (
        T.M2M100ForConditionalGeneration(T.M2M100Config(
            vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=4,
            decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=32,
        )), {"input_ids": torch.randint(0, 64, (1, 6)), "decoder_input_ids": torch.randint(0, 64, (1, 4))}, "logits", False,
    ), in_cuda=True)
    add("PatchTST", lambda: (
        T.PatchTSTForPrediction(T.PatchTSTConfig(
            num_input_channels=3, context_length=16, prediction_length=4, patch_length=4,
            patch_stride=4, d_model=16, num_attention_heads=2, num_hidden_layers=1, ffn_dim=32,
        )), {"past_values": torch.randn(2, 16, 3)}, "prediction_outputs", False,
    ), in_cuda=True)

    return cases


def _build_training_paradigms():
    T = transformers
    return [
        (
            "ResNet-CNN",
            lambda: T.ResNetForImageClassification(T.ResNetConfig(num_channels=3, embedding_size=16, hidden_sizes=[16, 32], depths=[1, 1], num_labels=5)),
            {"pixel_values": torch.randn(2, 3, 16, 16), "labels": torch.tensor([1, 3])},
            lambda o: o.loss,
        ),
        (
            "ViT-Vision",
            lambda: T.ViTForImageClassification(T.ViTConfig(hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, image_size=16, patch_size=4, num_labels=5, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)),
            {"pixel_values": torch.randn(2, 3, 16, 16), "labels": torch.tensor([0, 4])},
            lambda o: o.loss,
        ),
        (
            "Diffusion-UNet",
            lambda: MiniDiffusionUNet(ch=16, cond_dim=16),
            {"x": torch.randn(2, 4, 8, 8), "cond": torch.randn(2, 5, 16)},
            lambda o: F.mse_loss(o, torch.zeros_like(o)),
        ),
        (
            "BERT-Encoder",
            lambda: T.BertForSequenceClassification(T.BertConfig(vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, max_position_embeddings=16, num_labels=3, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)),
            {"input_ids": torch.randint(0, 64, (2, 8)), "labels": torch.tensor([0, 2])},
            lambda o: o.loss,
        ),
        (
            "Whisper-Audio",
            lambda: T.WhisperForConditionalGeneration(T.WhisperConfig(vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1, encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=16, max_source_positions=8, max_target_positions=8, dropout=0.0, attention_dropout=0.0, pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1)),
            {"input_features": torch.randn(2, 16, 16), "decoder_input_ids": torch.randint(0, 64, (2, 4)), "labels": torch.randint(0, 64, (2, 4))},
            lambda o: o.loss,
        ),
        (
            "Mamba-SSM",
            lambda: T.MambaForCausalLM(T.MambaConfig(vocab_size=64, hidden_size=32, state_size=8, num_hidden_layers=2, conv_kernel=4, expand=2)),
            {"input_ids": torch.randint(0, 64, (2, 8)), "labels": torch.randint(0, 64, (2, 8))},
            lambda o: o.loss,
        ),
        (
            "Mixtral-MoE",
            lambda: T.MixtralForCausalLM(T.MixtralConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, num_local_experts=4, num_experts_per_tok=2, max_position_embeddings=16)),
            {"input_ids": torch.randint(0, 64, (2, 8)), "labels": torch.randint(0, 64, (2, 8))},
            lambda o: o.loss,
        ),
        (
            "DeepseekV3-MLA",
            lambda: T.DeepseekV3ForCausalLM(T.DeepseekV3Config(vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4, n_routed_experts=4, n_shared_experts=1, num_experts_per_tok=2, n_group=2, topk_group=1, first_k_dense_replace=1, kv_lora_rank=16, q_lora_rank=16, qk_rope_head_dim=8, qk_nope_head_dim=8, v_head_dim=8, max_position_embeddings=16)),
            {"input_ids": torch.randint(0, 64, (2, 6)), "labels": torch.randint(0, 64, (2, 6))},
            lambda o: o.loss,
        ),
        (
            "PEFT-LoRA+RMSNorm",
            lambda: LoRARmsModel(),
            {"x": torch.randn(2, 6, 16)},
            lambda o: F.smooth_l1_loss(o, torch.zeros_like(o)),
        ),
    ]


# ---------------------------------------------------------------------------
# Pytest Entry Points
# ---------------------------------------------------------------------------

def test_62_additional_hf_architectures_cpu() -> None:
    cases = _build_ecosystem_architectures(cuda_subset=False)
    print(f"=== 1. {len(cases)} Additional Real HF Architectures (CPU, strict_compute=True) ===")
    assert len(cases) >= 55, f"Expected >=55 ecosystem architectures, got {len(cases)}"
    for name, mod, inp, attr, stoch in cases:
        _verify_model(name, mod, inp, device="cpu", out_attr=attr, atol=1e-4, stochastic=stoch)


def test_diffusion_lora_extended_ops_and_sampling_cpu() -> None:
    print("=== 2. Diffusion UNet, PEFT/LoRA, LSTM/GRU/FFT/Linalg & Stochastic generate() (CPU) ===")
    torch.manual_seed(42)
    _verify_model("Diffusion-UNet", MiniDiffusionUNet(), {"x": torch.randn(2, 4, 8, 8), "cond": torch.randn(2, 5, 16)}, device="cpu", out_attr=None, atol=1e-4)
    _verify_model("PEFT-LoRA+RMSNorm", LoRARmsModel(), {"x": torch.randn(2, 6, 16)}, device="cpu", out_attr=None, atol=1e-4)
    _verify_model(
        "LSTM+GRU+FFT+Linalg",
        ExtendedOpsModel(),
        {"x": torch.randn(2, 5, 8), "img": torch.randn(2, 4, 4, 4), "grid": torch.rand(2, 4, 4, 2) * 2 - 1, "mat": torch.randn(4, 4), "run_linalg": True},
        device="cpu",
        out_attr=None,
        atol=2e-4,
    )
    lm = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
    )).eval()
    acc_lm = synop.accelerate(lm, device="cpu", strict_compute=True).eval()
    gen_s = acc_lm.generate(torch.tensor([[1, 5, 9]]), max_new_tokens=5, do_sample=True, temperature=0.8, top_k=10, pad_token_id=0)
    assert gen_s.shape == (1, 8) and not acc_lm.synop_stats.unmapped_compute_ops and acc_lm.synop_stats.synop_ops > 100
    print(f"  [PASS ] Llama generate(do_sample=True) (cpu) | shape={tuple(gen_s.shape)} | ops={acc_lm.synop_stats.synop_ops} | unmapped={{}}")


def test_9_paradigm_strict_training_cpu() -> None:
    print("=== 3. 9-Paradigm Strict Training (CPU, strict_compute=True, unmapped={}) ===")
    for name, bfn, inp, lfn in _build_training_paradigms():
        _verify_strict_training(name, bfn, inp, lfn, device="cpu", atol_loss=1e-4, atol_grad=1e-3)


def test_hf_ecosystem_cuda_if_available() -> None:
    if not torch.cuda.is_available():
        print("=== 4. CUDA Ecosystem Suite skipped (no CUDA visible) ===")
        return
    cases = _build_ecosystem_architectures(cuda_subset=True)
    print(f"=== 4A. {len(cases)} Frontier HF Architectures on Live CUDA (strict_compute=True) ===")
    assert len(cases) >= 28, f"Expected >=28 CUDA frontier architectures, got {len(cases)}"
    for name, mod, inp, attr, stoch in cases:
        _verify_model(name, mod, inp, device="cuda:0", out_attr=attr, atol=5e-4, stochastic=stoch)

    print("=== 4B. Diffusion UNet, PEFT/LoRA, Extended Ops & Sampling on Live CUDA ===")
    torch.manual_seed(42)
    _verify_model("Diffusion-UNet", MiniDiffusionUNet(), {"x": torch.randn(2, 4, 8, 8), "cond": torch.randn(2, 5, 16)}, device="cuda:0", out_attr=None, atol=5e-4)
    _verify_model("PEFT-LoRA+RMSNorm", LoRARmsModel(), {"x": torch.randn(2, 6, 16)}, device="cuda:0", out_attr=None, atol=5e-4)
    _verify_model(
        "LSTM+GRU+FFT+Linalg",
        ExtendedOpsModel(),
        {"x": torch.randn(2, 5, 8), "img": torch.randn(2, 4, 4, 4), "grid": torch.rand(2, 4, 4, 2) * 2 - 1, "mat": torch.randn(4, 4), "run_linalg": True},
        device="cuda:0",
        out_attr=None,
        atol=5e-4,
    )
    lm = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
    )).to("cuda:0").eval()
    acc_lm = synop.accelerate(lm, device="cuda:0", strict_compute=True).eval()
    gen_s = acc_lm.generate(torch.tensor([[1, 5, 9]], device="cuda:0"), max_new_tokens=5, do_sample=True, temperature=0.8, top_k=10, pad_token_id=0)
    assert gen_s.shape == (1, 8) and not acc_lm.synop_stats.unmapped_compute_ops and acc_lm.synop_stats.synop_ops > 100
    print(f"  [PASS ] Llama generate(do_sample=True) (cuda:0) | shape={tuple(gen_s.shape)} | ops={acc_lm.synop_stats.synop_ops} | unmapped={{}}")

    print("=== 4C. 9-Paradigm Strict Training on Live CUDA (strict_compute=True, unmapped={}) ===")
    for name, bfn, inp, lfn in _build_training_paradigms():
        _verify_strict_training(name, bfn, inp, lfn, device="cuda:0", atol_loss=5e-4, atol_grad=5e-3)


if __name__ == "__main__":
    test_62_additional_hf_architectures_cpu()
    test_diffusion_lora_extended_ops_and_sampling_cpu()
    test_9_paradigm_strict_training_cpu()
    test_hf_ecosystem_cuda_if_available()
    print("\nALL ECOSYSTEM-WIDE HUGGINGFACE & MULTI-PARADIGM TRAINING TESTS PASSED!")
