#!/usr/bin/env python3
"""Universal Layer/Hierarchy-Level HuggingFace Reinterpretation Suite for SynOP.

Verifies that SynOP's own layer, structural-block, and op-dispatch implementations cover
23 diverse real `transformers` model families with ZERO model-class hardcoding and
100% leaf + 100% SynOP compute coverage (`strict_compute=True`, `unmapped={}`):
  - Dense Decoder LLMs: Llama, Qwen2, Qwen3, Gemma2, Gemma3-Text, Mistral, Phi3, GPT-2
  - Mixture-of-Experts (MoE) LLMs: Mixtral-MoE, Qwen2MoE
  - State-Space Models (SSM): Mamba-SSM
  - Bidirectional Encoders: BERT, DeBERTa-v2
  - Vision & Hierarchical Vision / CNN: ViT, Swin, ConvNeXt, ResNet
  - Audio & Seq2Seq: Whisper, Wav2Vec2, T5, BART
  - Multimodal: CLIP, SigLIP
Plus:
  - Padded `attention_mask` batch parity + multi-step KV-cache decode + `acc.generate()` exact match
  - Pure-SynOP duck-typed structural blocks (GatedMLP) with native Rust `Tape` autograd
  - Live HuggingFace training with `strict_compute=True` (`labels=ids` Trainer path & external loss, CPU + CUDA)
  - Zero-copy `synop.save_pretrained` <-> `synop.from_pretrained` (Rust `OsMmapFile` + `HfConfig` + `ArchitectureRegistry`) <-> `transformers` roundtrip
"""

from __future__ import annotations

import copy
import os
import tempfile

import torch
import transformers

import synop


def _run_family(
    name: str,
    model: torch.nn.Module,
    inputs: dict,
    *,
    device: str = "cpu",
    out_attr: str = "logits",
    atol: float = 1e-4,
    dtype: torch.dtype = torch.float32,
) -> None:
    model = model.to(device=device, dtype=dtype).eval()
    ref_model = copy.deepcopy(model).eval()
    dev_inputs = {
        k: (v.to(device=device, dtype=dtype) if v.is_floating_point() else v.to(device=device))
        for k, v in inputs.items()
    }
    with torch.no_grad():
        ref_out = ref_model(**dev_inputs)
        ref_t = getattr(ref_out, out_attr) if out_attr else ref_out

    acc = synop.accelerate(model, device=device, strict_compute=True)
    acc.eval()
    with torch.no_grad():
        got_out = acc(**dev_inputs)
        got_t = getattr(got_out, out_attr) if out_attr else got_out

    err = (got_t.float() - ref_t.float()).abs().max().item()
    rep = acc.synop_report
    st = acc.synop_stats
    assert rep.converted_layers == rep.total_leaf_layers, (
        f"[{name}/{device}] missed leaves: {[x for x in rep.layer_map if x[2].startswith('fallback(')]}"
    )
    assert st.synop_ops > 0, f"[{name}/{device}] expected >0 synop ops!"
    assert not st.unmapped_compute_ops, f"[{name}/{device}] unmapped compute ops: {st.unmapped_compute_ops}"
    assert err <= atol, f"[{name}/{device}] max_err={err:.3e} > {atol}"
    print(
        f"  [PASS] {name:<12s} ({device:<6s} {str(dtype).split('.')[-1]:<8s}) | "
        f"err={err:.2e} | leaves={rep.converted_layers:2d}/{rep.total_leaf_layers:2d} (100%) | "
        f"synop_ops={st.synop_ops:3d} (100% cov)"
    )


def _build_23_hf_families():
    torch.manual_seed(42)
    fams = [
        (
            "Llama",
            transformers.LlamaForCausalLM(transformers.LlamaConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "logits",
        ),
        (
            "Qwen2",
            transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "logits",
        ),
        (
            "Qwen3",
            transformers.Qwen3ForCausalLM(transformers.Qwen3Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "logits",
        ),
        (
            "Gemma2",
            transformers.Gemma2ForCausalLM(transformers.Gemma2Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
                sliding_window=16, query_pre_attn_scalar=8,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "logits",
        ),
        (
            "Gemma3-Text",
            transformers.Gemma3ForCausalLM(transformers.Gemma3TextConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, head_dim=8, max_position_embeddings=32,
                sliding_window=16,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6))},
            "logits",
        ),
        (
            "Mistral",
            transformers.MistralForCausalLM(transformers.MistralConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32, sliding_window=16,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "logits",
        ),
        (
            "Phi3",
            transformers.Phi3ForCausalLM(transformers.Phi3Config(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                pad_token_id=0, bos_token_id=1, eos_token_id=2,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6))},
            "logits",
        ),
        (
            "Mixtral-MoE",
            transformers.MixtralForCausalLM(transformers.MixtralConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                num_attention_heads=4, num_key_value_heads=2, num_local_experts=4,
                num_experts_per_tok=2, max_position_embeddings=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6))},
            "logits",
        ),
        (
            "Qwen2MoE",
            transformers.Qwen2MoeForCausalLM(transformers.Qwen2MoeConfig(
                vocab_size=64, hidden_size=32, intermediate_size=64, moe_intermediate_size=32,
                shared_expert_intermediate_size=32, num_hidden_layers=1, num_attention_heads=4,
                num_key_value_heads=2, num_experts=4, num_experts_per_tok=2, max_position_embeddings=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6))},
            "logits",
        ),
        (
            "Mamba-SSM",
            transformers.MambaForCausalLM(transformers.MambaConfig(
                vocab_size=64, hidden_size=32, state_size=8, num_hidden_layers=1, conv_kernel=4, expand=2,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6))},
            "logits",
        ),
        (
            "GPT-2",
            transformers.GPT2LMHeadModel(transformers.GPT2Config(
                vocab_size=64, n_embd=32, n_layer=2, n_head=4, n_positions=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "logits",
        ),
        (
            "BERT",
            transformers.BertModel(transformers.BertConfig(
                vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
                intermediate_size=64, max_position_embeddings=32,
            )),
            {"input_ids": torch.randint(0, 64, (2, 8))},
            "last_hidden_state",
        ),
        (
            "DeBERTa-v2",
            transformers.DebertaV2Model(transformers.DebertaV2Config(
                vocab_size=64, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                intermediate_size=64, max_position_embeddings=16,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6))},
            "last_hidden_state",
        ),
        (
            "ViT",
            transformers.ViTForImageClassification(transformers.ViTConfig(
                image_size=16, patch_size=4, num_channels=3, hidden_size=32,
                num_hidden_layers=2, num_attention_heads=4, intermediate_size=64, num_labels=5,
            )),
            {"pixel_values": torch.randn(2, 3, 16, 16)},
            "logits",
        ),
        (
            "Swin",
            transformers.SwinForImageClassification(transformers.SwinConfig(
                image_size=16, patch_size=4, num_channels=3, embed_dim=16,
                depths=[1, 1], num_heads=[2, 4], window_size=2, num_labels=5,
            )),
            {"pixel_values": torch.randn(2, 3, 16, 16)},
            "logits",
        ),
        (
            "ConvNeXt",
            transformers.ConvNextForImageClassification(transformers.ConvNextConfig(
                num_channels=3, patch_size=2, num_stages=2, hidden_sizes=[16, 32],
                depths=[1, 1], num_labels=5,
            )),
            {"pixel_values": torch.randn(2, 3, 16, 16)},
            "logits",
        ),
        (
            "ResNet",
            transformers.ResNetForImageClassification(transformers.ResNetConfig(
                num_channels=3, embedding_size=16, hidden_sizes=[16, 32], depths=[1, 1], num_labels=5,
            )),
            {"pixel_values": torch.randn(2, 3, 32, 32)},
            "logits",
        ),
        (
            "Whisper",
            transformers.WhisperModel(transformers.WhisperConfig(
                vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=4, decoder_attention_heads=4,
                encoder_ffn_dim=64, decoder_ffn_dim=64, num_mel_bins=16,
                max_source_positions=8, max_target_positions=16,
                pad_token_id=0, bos_token_id=1, eos_token_id=2, decoder_start_token_id=1,
            )),
            {"input_features": torch.randn(2, 16, 16), "decoder_input_ids": torch.randint(0, 64, (2, 4))},
            "last_hidden_state",
        ),
        (
            "Wav2Vec2",
            transformers.Wav2Vec2Model(transformers.Wav2Vec2Config(
                vocab_size=32, hidden_size=32, num_hidden_layers=1, num_attention_heads=4,
                intermediate_size=64, conv_dim=(16, 16), conv_stride=(2, 2), conv_kernel=(4, 2),
                num_conv_pos_embeddings=8, num_conv_pos_embedding_groups=4,
            )),
            {"input_values": torch.randn(2, 32)},
            "last_hidden_state",
        ),
        (
            "T5",
            transformers.T5Model(transformers.T5Config(
                vocab_size=64, d_model=32, d_kv=8, d_ff=64, num_layers=1, num_heads=4,
                relative_attention_num_buckets=8,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6)), "decoder_input_ids": torch.randint(0, 64, (2, 4))},
            "last_hidden_state",
        ),
        (
            "BART",
            transformers.BartModel(transformers.BartConfig(
                vocab_size=64, d_model=32, encoder_layers=1, decoder_layers=1,
                encoder_attention_heads=4, decoder_attention_heads=4,
                encoder_ffn_dim=64, decoder_ffn_dim=64, max_position_embeddings=16,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6)), "decoder_input_ids": torch.randint(0, 64, (2, 4))},
            "last_hidden_state",
        ),
        (
            "CLIP",
            transformers.CLIPModel(transformers.CLIPConfig(
                text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16},
                vision_config={"image_size": 16, "patch_size": 4, "num_channels": 3, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4},
                projection_dim=16,
            )),
            {"input_ids": torch.randint(0, 64, (2, 6)), "pixel_values": torch.randn(2, 3, 16, 16)},
            "logits_per_image",
        ),
        (
            "SigLIP",
            transformers.SiglipModel(transformers.SiglipConfig(
                text_config={"vocab_size": 64, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4, "max_position_embeddings": 16},
                vision_config={"image_size": 16, "patch_size": 4, "num_channels": 3, "hidden_size": 32, "intermediate_size": 64, "num_hidden_layers": 1, "num_attention_heads": 4},
            )),
            {"input_ids": torch.randint(0, 64, (2, 6)), "pixel_values": torch.randn(2, 3, 16, 16)},
            "logits_per_image",
        ),
    ]
    return fams


def test_23_hf_families_cpu() -> None:
    print("=== 1. 23 Real HuggingFace Families (CPU, strict_compute=True) ===")
    for name, model, inputs, out_attr in _build_23_hf_families():
        _run_family(name, model, inputs, device="cpu", out_attr=out_attr, atol=1e-4)


def test_23_hf_families_cuda_if_available() -> None:
    if not torch.cuda.is_available():
        print("=== 2. CUDA skipped (no CUDA visible) ===")
        return
    print("=== 2. 23 Real HuggingFace Families (CUDA F32 + Qwen2-BF16, strict_compute=True) ===")
    for name, model, inputs, out_attr in _build_23_hf_families():
        _run_family(name, model, inputs, device="cuda:0", out_attr=out_attr, atol=5e-4)
    q2 = transformers.Qwen2ForCausalLM(transformers.Qwen2Config(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
    ))
    _run_family("Qwen2-BF16", q2, {"input_ids": torch.randint(0, 64, (2, 8))}, device="cuda:0", atol=5e-2, dtype=torch.bfloat16)


def test_padded_masks_kv_cache_and_generate() -> None:
    devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
    print(f"=== 3. Padded Masks, KV-Cache Decode & acc.generate() ({', '.join(devices)}, strict_compute=True) ===")
    for dev in devices:
        torch.manual_seed(123)
        cfg = transformers.Qwen2Config(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
        )
        ref = transformers.Qwen2ForCausalLM(cfg).to(dev).eval()
        acc = synop.accelerate(copy.deepcopy(ref), device=dev, strict_compute=True)
        acc.eval()

        # 1. Padded attention_mask batch parity
        ids = torch.randint(1, 64, (2, 8), device=dev)
        mask = torch.tensor([[1, 1, 1, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0, 0]], device=dev)
        with torch.no_grad():
            ref_logits = ref(input_ids=ids, attention_mask=mask).logits
            got_logits = acc(input_ids=ids, attention_mask=mask).logits
        pad_err = (got_logits - ref_logits).abs().max().item()
        assert pad_err < 1e-4, f"[{dev}] padded mask err={pad_err}"
        assert not acc.synop_stats.unmapped_compute_ops

        # 2. Multi-step autoregressive KV-cache decode + acc.generate()
        prompt = torch.randint(1, 64, (1, 5), device=dev)
        with torch.no_grad():
            ref_gen = ref.generate(prompt, max_new_tokens=6, do_sample=False, use_cache=True, pad_token_id=0)
            acc_gen = acc.generate(prompt, max_new_tokens=6, do_sample=False, use_cache=True, pad_token_id=0)
        assert torch.equal(ref_gen, acc_gen), f"[{dev}] acc.generate token mismatch: {ref_gen} vs {acc_gen}"
        assert not acc.synop_stats.unmapped_compute_ops
        assert acc.synop_stats.synop_ops > 100
        print(
            f"  [PASS] {dev:<6s} | padded_mask_err={pad_err:.2e} | "
            f"acc.generate(6 tokens, KV-cache) exact_match=True | synop_ops={acc.synop_stats.synop_ops} (100% cov)"
        )


def test_structural_blocks_pure_synop_tape_autograd() -> None:
    print("=== 4. Structural Blocks (HF LlamaMLP -> Pure SynOP Native + Rust Tape Autograd) ===")
    torch.manual_seed(7)
    llama = transformers.LlamaForCausalLM(transformers.LlamaConfig(
        vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
    ))
    hf_mlp = llama.model.layers[0].mlp.eval()
    syn_mlp = synop.accelerate(hf_mlp, device="cpu")
    assert syn_mlp.synop_report.native_blocks == 1, "HF Gated MLP must reinterpret as pure-SynOP native block!"

    x_pt = torch.randn(4, 16)
    with torch.no_grad():
        ref_y = hf_mlp(x_pt)
    x_syn = synop.from_dlpack(x_pt)
    got_y = syn_mlp(x_syn)
    assert isinstance(got_y, synop.Tensor)
    err = (torch.from_dlpack(got_y) - ref_y).abs().max().item()
    assert err < 1e-5, f"Pure-SynOP GatedMLP err={err}"

    syn_mlp.train()
    opt = synop.optim.AdamW(syn_mlp.parameters(), lr=5e-2)
    target = synop.Tensor.ones([4, 16])
    losses = []
    with synop.analysis_engine():
        for _ in range(15):
            opt.zero_grad()
            pred = syn_mlp(x_syn)
            loss = synop.functional.mse_loss(pred, target)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
    assert losses[-1] < losses[0] * 0.5, f"Pure-SynOP GatedMLP Tape training did not converge: {losses}"
    print(f"  [PASS] Pure-SynOP HF GatedMLP parity err={err:.2e} | Rust Tape loss {losses[0]:.4f} -> {losses[-1]:.4f}")


def test_live_hf_strict_training_and_safetensors_roundtrip() -> None:
    devices = ["cpu"] + (["cuda:0"] if torch.cuda.is_available() else [])
    print(f"=== 5. Live HF Strict Training ({', '.join(devices)}, strict_compute=True, 100% SynOP) & Mmap Safetensors Roundtrip ===")
    for dev in devices:
        torch.manual_seed(11)
        cfg = transformers.LlamaConfig(
            vocab_size=48, hidden_size=24, intermediate_size=48, num_hidden_layers=1,
            num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=16,
        )
        ref_m = transformers.LlamaForCausalLM(cfg).to(dev).train()
        syn_src = copy.deepcopy(ref_m).train()
        acc_m = synop.accelerate(syn_src, device=dev, strict_compute=True)

        ids = torch.randint(0, 48, (2, 6), device=dev)
        # 1. HuggingFace Trainer native path (`labels=ids`, internal F.cross_entropy!) with 100% SynOP compute!
        ref_loss = ref_m(input_ids=ids, labels=ids).loss
        ref_loss.backward()

        acc_loss = acc_m(input_ids=ids, labels=ids).loss
        acc_loss.backward()

        loss_diff = abs(float(acc_loss.item()) - float(ref_loss.item()))
        max_grad_diff = 0.0
        for (n1, p1), (n2, p2) in zip(ref_m.named_parameters(), syn_src.named_parameters()):
            assert n1 == n2 and p1.grad is not None and p2.grad is not None, f"[{dev}] Missing grad for {n1}"
            max_grad_diff = max(max_grad_diff, (p1.grad - p2.grad).abs().max().item())
        assert not acc_m.synop_stats.unmapped_compute_ops, f"[{dev}] unmapped training ops: {acc_m.synop_stats.unmapped_compute_ops}"
        assert loss_diff < 1e-4, f"[{dev}] Live HF training loss diff={loss_diff}"
        assert max_grad_diff < 1e-4, f"[{dev}] Live HF training grad diff={max_grad_diff}"

        # 2. Multi-step optimization convergence
        opt = torch.optim.AdamW(syn_src.parameters(), lr=2e-2)
        step_losses = []
        for _ in range(6):
            opt.zero_grad()
            l = acc_m(input_ids=ids, labels=ids).loss
            l.backward()
            opt.step()
            step_losses.append(float(l.item()))
        assert step_losses[-1] < step_losses[0], f"[{dev}] Live HF training loss failed to decrease: {step_losses}"

        # 3. Zero-copy Rust MmapFile save_pretrained -> synop.from_pretrained -> transformers reload (once on CPU or CUDA)
        if dev == devices[0]:
            with tempfile.TemporaryDirectory() as tmpdir:
                save_dir = os.path.join(tmpdir, "synop_llama_ckpt")
                synop.save_pretrained(syn_src, save_dir, config=cfg.to_dict())
                bundle = synop.from_pretrained(save_dir, device="cpu")
                assert bundle.model_type == "llama"
                assert bundle.hf_config is not None
                assert bundle.supported_by_rust_registry is True
                assert bundle.num_tensors == len(syn_src.state_dict())

                reloaded = transformers.AutoModelForCausalLM.from_pretrained(save_dir).eval()
                for k, v_orig in syn_src.state_dict().items():
                    v_rel = reloaded.state_dict()[k]
                    assert (v_orig.cpu() - v_rel).abs().max().item() == 0.0, f"Checkpoint roundtrip mismatch on {k}"

        print(
            f"  [PASS] {dev:<6s} strict training (labels=ids): loss_diff={loss_diff:.2e}, max_grad_diff={max_grad_diff:.2e}, "
            f"loss {step_losses[0]:.4f} -> {step_losses[-1]:.4f}, ops={acc_m.synop_stats.synop_ops} (100% cov, unmapped={{}})"
        )


if __name__ == "__main__":
    test_23_hf_families_cpu()
    test_23_hf_families_cuda_if_available()
    test_padded_masks_kv_cache_and_generate()
    test_structural_blocks_pure_synop_tape_autograd()
    test_live_hf_strict_training_and_safetensors_roundtrip()
    print("\nALL 23-FAMILY UNIVERSAL HUGGINGFACE REINTERPRETATION & STRICT TRAINING TESTS PASSED!")
