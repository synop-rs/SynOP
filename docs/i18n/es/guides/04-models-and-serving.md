# 04 — Modelos y servicio de alto rendimiento (`synop-model` y `synop-serve`)

Las capas 4 y 5 proporcionan registros de modelos integrados, gestión de estado en tiempo de ejecución con copia cero, tokenización multilingüe y pipelines de servicio listos para producción en **6 paradigmas de inferencia**.

---

## 1. Capa 4 — Catálogo integrado de arquitecturas de modelos (`synop-model`)

`synop-model` incluye **más de 31 recetas de modelos integradas** que cubren texto, visión, audio, vídeo, 3D, multimodalidad, modelos de espacio de estados y redes de impulsos, acompañadas de un contenedor de estado en tiempo de ejecución Copy-on-Write (`CoW`) y verificación de integridad de parámetros mediante Blake2b.

### Familias de modelos compatibles

| Modalidad / Paradigma | Familias integradas |
| :--- | :--- |
| **LLMs autorregresivos** | Llama (1/2/3/4), Qwen (2/2.5/3), Mistral, Gemma (1/2/3), DeepSeek (V2/V3 MLA + MoE), Mixtral, GPT-2, GPT-NeoX, Phi |
| **Lineales / Híbridos / SSM** | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet, Hybrid Transformer-SSM, TTT-Linear, H-Net |
| **Visión y multimodalidad** | ViT, DINOv2, SigLIP, CLIP, ConvNeXt, Vision-Language (`VLM`), Deformable DETR |
| **Difusión y Flow Matching** | DiT, Flux, SD3 / Rectified Flow, Video DiT, Discrete Block Diffusion |
| **Audio y habla** | Whisper, Conformer-RNNT, Speech Codec-LM (Multi-Codebook RVQ/FSQ) |
| **3D / Científico / SNN** | Instant-NGP NeRF, 3DGS, FNO-2D, Equivariant GNN, Spikformer / AELIF SNN |

### Tokenizadores y pesos (`synop-model` + `synop-io`)
- **Tokenizadores nativos en Rust**: tokenizadores sin dependencias para BPE (a nivel de bytes / TikToken / `tokenizer.json` de HuggingFace), WordPiece y Unigram/SentencePiece, con soporte para tokens especiales y plantillas de chat.
- **Carga de pesos sin Pickle**: carga directa mapeada en memoria desde **Safetensors** y **GGUF v3** (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, `FP8`) con validación de forma, tipo de dato y finitud, además de acoplamiento en caliente de adaptadores LoRA (`adapter.rs`).
- **Estado de ejecución CoW**: caché KV clonable, estados recurrentes de SSM y capas superpuestas de adaptadores mediante identificadores copy-on-write `Arc` en $O(1)$.

---

## 2. Capa 5 — Motor de servicio en producción (`synop-serve`)

`synop-serve` ofrece un entorno de ejecución de inferencia integrable en Rust puro, diseñado para servicio de baja latencia y alto rendimiento sin dependencias externas de C++.

### Subsistemas centrales de servicio

```mermaid
flowchart LR
    REQ["Solicitudes entrantes<br/>(Texto / Imagen / Vídeo / Audio)"] --> SCH["Planificador de<br/>Continuous Batching"]
    SCH --> RAD["Prefix Radix Cache<br/>(KV de prompt compartido)"]
    SCH --> PKV["Asignador de bloques Paged KV<br/>(Cero fragmentación)"]
    SCH --> LORA["Enrutador Multi-LoRA<br/>(Adaptadores por solicitud)"]
    RAD & PKV & LORA --> EXEC["Motor de ejecución<br/>(Prefill / Decode / Desagregado)"]
    EXEC --> SPEC["Verificador especulativo<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Salida en streaming + Telemetría"]
```

- **Planificador de Continuous Batching**: planificación por iteración a nivel de token con desalojo (preemption), prefill fragmentado, colas de prioridad y seguimiento de SLA de latencia.
- **Paged KV Cache**: bloques físicos de KV de tamaño fijo mapeados mediante tablas de bloques por secuencia (`paged_attention_splitk` y `absorbed_mla_paged_attention`), eliminando la fragmentación externa de memoria.
- **Prefix Radix Cache**: compartición automática de prefijos entre prompts del sistema, plantillas few-shot y despliegues tree-of-thought (cero cómputo redundante de prefill).
- **Intercambio en caliente Multi-LoRA**: sirve múltiples adaptadores LoRA ajustados de forma simultánea dentro de un mismo lote continuo.
- **Borradores especulativos y por difusión de bloques**:
  - `DSparkConfidenceDrafter` (borradores especulativos controlados por confianza)
  - `DFlashBlockDiffusionDrafter` (borradores paralelos por difusión de bloques)
  - `MtpModuleChain` (cabezas de predicción multitoken)
  con muestreo por rechazo exacto para que las distribuciones de salida permanezcan matemáticamente idénticas a las del modelo objetivo.

### 6 paradigmas de servicio

1. **Streaming autorregresivo de tokens** (LLMs y VLMs con Paged KV + decodificación especulativa)
2. **Eliminación iterativa de ruido / muestreo de flujo** (DiT de imagen/vídeo, Flux, Rectified Flow, generadores de pocos pasos DMD2/sCM)
3. **Encoder-Decoder / streaming de audio** (Whisper, Conformer-RNNT, Audio-LM multicódigo)
4. **Lotes de embeddings y reranking** (codificadores bidireccionales de alto rendimiento)
5. **Prefill / Decode desagregado** (grupos separados de prefill y decode conectados mediante transferencia de KV)
6. **Servicio en borde / embebido en binario único** (servicio cuantizado GGUF `Q4_0`/`Q4_K` en CPU, Metal UMA, Android JNI, iOS, Unity y Unreal Engine 5)

---

## 3. Ejemplo rápido (Python)

```python
import synop.serve as ss

# Configure continuous batching + paged KV serving engine
cfg = ss.EngineConfig(max_batch_size=32, max_seq_len=4096, kv_block_size=16)
print(cfg)
```

Para las APIs completas de servicio en C99/C++20, C#, TypeScript y Java, consulta [08 — Interoperabilidad políglota y motores de juegos/móviles](08-polyglot-interop-and-engines.md).
