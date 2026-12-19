# 04 — Modelle & Hochdurchsatz-Serving (`synop-model` & `synop-serve`)

Die Schichten 4 und 5 liefern integrierte Modellregister, Zero-Copy-Laufzeitzustandsverwaltung, mehrsprachige Tokenisierung und produktionstaugliche Serving-Pipelines für **6 Inferenzparadigmen**.

---

## 1. Layer 4 — Katalog integrierter Modellarchitekturen (`synop-model`)

`synop-model` enthält **31+ integrierte Modellrezepte** für Text, Vision, Audio, Video, 3D, Multimodalität, State-Space-Modelle und Spiking-Architekturen — kombiniert mit einem Copy-on-Write-(`CoW`)-Laufzeitzustandscontainer und Blake2b-Integritäts-Hashing für Parameter.

### Unterstützte Modellfamilien

| Modalität / Paradigma | Integrierte Familien |
| :--- | :--- |
| **Autoregressive LLMs** | Llama (1/2/3/4), Qwen (2/2.5/3), Mistral, Gemma (1/2/3), DeepSeek (V2/V3 MLA + MoE), Mixtral, GPT-2, GPT-NeoX, Phi |
| **Linear / Hybrid / SSM** | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet, Hybrid Transformer-SSM, TTT-Linear, H-Net |
| **Vision & Multimodal** | ViT, DINOv2, SigLIP, CLIP, ConvNeXt, Vision-Language (`VLM`), Deformable DETR |
| **Diffusion & Flow Matching** | DiT, Flux, SD3 / Rectified Flow, Video DiT, Discrete Block Diffusion |
| **Audio & Sprache** | Whisper, Conformer-RNNT, Speech Codec-LM (Multi-Codebook RVQ/FSQ) |
| **3D / Scientific / SNN** | Instant-NGP NeRF, 3DGS, FNO-2D, Equivariant GNN, Spikformer / AELIF SNN |

### Tokenizer & Gewichte (`synop-model` + `synop-io`)
- **Native Rust-Tokenizer**: Abhängigkeitsfreie BPE- (Byte-Level / TikToken / HuggingFace `tokenizer.json`), WordPiece- und Unigram-/SentencePiece-Tokenizer mit Unterstützung für Spezial-Tokens und Chat-Templates.
- **Zero-Pickle-Gewichtsladen**: Direktes speicherabgebildetes Laden aus **Safetensors** und **GGUF v3** (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, `FP8`) mit Shape-, Dtype- und Endlichkeitsprüfung sowie Hot-Attachment für LoRA-Adapter (`adapter.rs`).
- **CoW-Laufzeitzustand**: Klonbare KV-Caches, rekurrente SSM-Zustände und Adapter-Overlays über `Arc`-Copy-on-Write-Handles in O(1).

---

## 2. Layer 5 — Produktions-Serving-Engine (`synop-serve`)

`synop-serve` bietet eine einbettbare, rein in Rust geschriebene Inferenz-Runtime für niedrige Latenz und hohen Durchsatz — ganz ohne externe C++-Abhängigkeiten.

### Zentrale Serving-Subsysteme

```mermaid
flowchart LR
    REQ["Eingehende Anfragen<br/>(Text / Bild / Video / Audio)"] --> SCH["Continuous-Batching-<br/>Scheduler"]
    SCH --> RAD["Prefix-Radix-Cache<br/>(Gemeinsames Prompt-KV)"]
    SCH --> PKV["Paged-KV-Block-Allokator<br/>(Keine Fragmentierung)"]
    SCH --> LORA["Multi-LoRA-Router<br/>(Adapter pro Anfrage)"]
    RAD & PKV & LORA --> EXEC["Execution Engine<br/>(Prefill / Decode / Disaggregated)"]
    EXEC --> SPEC["Speculative Verifier<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Streaming-Ausgabe + Telemetrie"]
```

- **Continuous-Batching-Scheduler**: Token-genaues Iterations-Scheduling mit Preemption, Chunked Prefill, Prioritätswarteschlangen und Latenz-SLA-Überwachung.
- **Paged KV Cache**: Physische KV-Blöcke fester Größe, abgebildet über sequenzspezifische Blocktabellen (`paged_attention_splitk` & `absorbed_mla_paged_attention`), wodurch externe Speicherfragmentierung vollständig entfällt.
- **Prefix Radix Cache**: Automatische gemeinsame Nutzung von Präfixen über System-Prompts, Few-Shot-Templates und Tree-of-Thought-Rollouts hinweg (keine redundante Prefill-Berechnung).
- **Multi-LoRA Hot-Swapping**: Parallele Bedienung mehrerer feinabgestimmter LoRA-Adapter innerhalb eines einzigen kontinuierlichen Batches.
- **Speculative & Block-Diffusion Drafting**:
  - `DSparkConfidenceDrafter` (konfidenzgesteuertes spekulatives Drafting)
  - `DFlashBlockDiffusionDrafter` (paralleles Block-Diffusion-Drafting)
  - `MtpModuleChain` (Multi-Token-Prediction-Heads)
  mit exaktem Rejection Sampling, sodass die Ausgabeverteilungen mathematisch identisch zum Zielmodell bleiben.

### 6 Serving-Paradigmen

1. **Autoregressives Token-Streaming** (LLMs & VLMs mit Paged KV + Speculative Decoding)
2. **Iteratives Denoising / Flow Sampling** (Bild-/Video-DiT, Flux, Rectified Flow, DMD2-/sCM-Few-Step-Generatoren)
3. **Encoder-Decoder- / Audio-Streaming** (Whisper, Conformer-RNNT, Multi-Codebook Audio-LM)
4. **Embedding- & Reranking-Batches** (Hochdurchsatz-Bidirektional-Encoder)
5. **Disaggregated Prefill / Decode** (Getrennte Prefill- und Decode-Pools verbunden über KV-Transfer)
6. **Edge- / Embedded-Single-Binary-Serving** (Quantisiertes GGUF-`Q4_0`/`Q4_K`-Serving auf CPU, Metal UMA, Android JNI, iOS, Unity und Unreal Engine 5)

---

## 3. Kurzbeispiel (Python)

```python
import synop.serve as ss

# Configure continuous batching + paged KV serving engine
cfg = ss.EngineConfig(max_batch_size=32, max_seq_len=4096, kv_block_size=16)
print(cfg)
```

Die vollständigen Serving-APIs für C99/C++20, C#, TypeScript und Java finden Sie unter [08 — Polyglotte Interoperabilität & Spiel-/Mobil-Engines](08-polyglot-interop-and-engines.md).
