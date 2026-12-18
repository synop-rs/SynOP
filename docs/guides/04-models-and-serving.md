# 04 — Models & High-Throughput Serving (`synop-model` & `synop-serve`)

Layers 4 and 5 provide built-in model registries, zero-copy runtime state management, multilingual tokenization, and production-grade serving pipelines across **6 inference paradigms**.

---

## 1. Layer 4 — Built-in Model Architecture Catalog (`synop-model`)

`synop-model` ships **31+ built-in model recipes** covering text, vision, audio, video, 3D, multimodal, state-space, and spiking architectures, paired with a Copy-on-Write (`CoW`) runtime state container and Blake2b parameter integrity hashing.

### Supported Model Families

| Modality / Paradigm | Built-in Families |
| :--- | :--- |
| **Autoregressive LLMs** | Llama (1/2/3/4), Qwen (2/2.5/3), Mistral, Gemma (1/2/3), DeepSeek (V2/V3 MLA + MoE), Mixtral, GPT-2, GPT-NeoX, Phi |
| **Linear / Hybrid / SSM** | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet, Hybrid Transformer-SSM, TTT-Linear, H-Net |
| **Vision & Multimodal** | ViT, DINOv2, SigLIP, CLIP, ConvNeXt, Vision-Language (`VLM`), Deformable DETR |
| **Diffusion & Flow Matching** | DiT, Flux, SD3 / Rectified Flow, Video DiT, Discrete Block Diffusion |
| **Audio & Speech** | Whisper, Conformer-RNNT, Speech Codec-LM (Multi-Codebook RVQ/FSQ) |
| **3D / Scientific / SNN** | Instant-NGP NeRF, 3DGS, FNO-2D, Equivariant GNN, Spikformer / AELIF SNN |

### Tokenizers & Weights (`synop-model` + `synop-io`)
- **Native Rust Tokenizers**: Zero-dependency BPE (byte-level / TikToken / HuggingFace `tokenizer.json`), WordPiece, and Unigram/SentencePiece tokenizers with special token and chat-template support.
- **Zero-Pickle Weight Loading**: Direct memory-mapped loading from **Safetensors** and **GGUF v3** (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, `FP8`) with shape/dtype/finiteness validation and LoRA adapter hot-attachment (`adapter.rs`).
- **CoW Runtime State**: Cloneable KV-cache, recurrent SSM states, and adapter overlays via O(1) `Arc` copy-on-write handles.

---

## 2. Layer 5 — Production Serving Engine (`synop-serve`)

`synop-serve` provides an embeddable, pure-Rust inference runtime engineered for low-latency, high-throughput serving without external C++ dependencies.

### Core Serving Subsystems

```mermaid
flowchart LR
    REQ["Incoming Requests<br/>(Text / Image / Video / Audio)"] --> SCH["Continuous Batching<br/>Scheduler"]
    SCH --> RAD["Prefix Radix Cache<br/>(Shared Prompt KV)"]
    SCH --> PKV["Paged KV Block Allocator<br/>(Zero Fragmentation)"]
    SCH --> LORA["Multi-LoRA Router<br/>(Per-Request Adapters)"]
    RAD & PKV & LORA --> EXEC["Execution Engine<br/>(Prefill / Decode / Disaggregated)"]
    EXEC --> SPEC["Speculative Verifier<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Streaming Output + Telemetry"]
```

- **Continuous Batching Scheduler**: Token-level iteration scheduling with preemption, chunked prefill, priority queues, and latency SLA tracking.
- **Paged KV Cache**: Fixed-size physical KV blocks mapped via per-sequence block tables (`paged_attention_splitk` & `absorbed_mla_paged_attention`), eliminating external memory fragmentation.
- **Prefix Radix Cache**: Automatic prefix sharing across system prompts, few-shot templates, and tree-of-thought rollouts (zero redundant prefill compute).
- **Multi-LoRA Hot-Swapping**: Serve multiple fine-tuned LoRA adapters simultaneously within a single continuous batch.
- **Speculative & Block-Diffusion Drafting**:
  - `DSparkConfidenceDrafter` (confidence-gated speculative drafting)
  - `DFlashBlockDiffusionDrafter` (parallel block diffusion drafting)
  - `MtpModuleChain` (multi-token prediction heads)
  with exact rejection sampling so output distributions remain mathematically identical to the target model.

### 6 Serving Paradigms

1. **Autoregressive Token Streaming** (LLMs & VLMs with Paged KV + Speculative Decoding)
2. **Iterative Denoising / Flow Sampling** (Image/Video DiT, Flux, Rectified Flow, DMD2/sCM few-step generators)
3. **Encoder-Decoder / Audio Streaming** (Whisper, Conformer-RNNT, Multi-Codebook Audio-LM)
4. **Embedding & Reranking Batches** (High-throughput bidirectional encoders)
5. **Disaggregated Prefill / Decode** (Separate prefill and decode pools connected over KV transfer)
6. **Edge / Embedded Single-Binary Serving** (GGUF `Q4_0`/`Q4_K` quantized serving on CPU, Metal UMA, Android JNI, iOS, Unity, and Unreal Engine 5)

---

## 3. Quick Example (Python)

```python
import synop.serve as ss

# Configure continuous batching + paged KV serving engine
cfg = ss.EngineConfig(max_batch_size=32, max_seq_len=4096, kv_block_size=16)
print(cfg)
```

For full C99/C++20, C#, TypeScript, and Java serving APIs, see [08 — Polyglot Interop & Game/Mobile Engines](08-polyglot-interop-and-engines.md).
