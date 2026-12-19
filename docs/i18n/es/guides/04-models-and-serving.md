# 04 — Modelos y servicio de alto rendimiento (`synop-model` y `synop-serve`)

Las Capas 4 y 5 ensamblan los bloques neuronales de Capa 3 en **más de 31 arquitecturas de modelos de producción** (`synop-model`) y los ejecutan dentro de un motor de servicio puro en Rust sin dependencias externas (`synop-serve`) a lo largo de **6 paradigmas de inferencia**. Ambos crates imponen una estricta separación arquitectónica (`INV-5`): **cero bucles de entrenamiento, cero optimizadores y cero ramas de dispositivo codificadas en duro**, de modo que exactamente el mismo código de servicio se ejecuta de forma idéntica en CPU, GPUs NVIDIA, Apple Metal UMA, Vulkan y aceleradores fuera del árbol (OOT).

---

## 1. Capa 4 — Organización de modelos y estado en tiempo de ejecución (`synop-model`)

### 1.1 Separación estricta en 3 vías: topología frente a pesos frente a estado CoW en tiempo de ejecución

Las bases de código de ML convencionales fusionan la estructura del grafo, los tensores de pesos, las cachés KV y los parches LoRA en un único objeto mutable `nn.Module`, lo que hace propensos a errores la búsqueda por haz (beam search), los adaptadores multiinquilino y las recargas de pesos sin tiempo de inactividad. `synop-model` divide cada modelo en **seis subsistemas ortogonales** (todos con `#![forbid(unsafe_code)]`):

| Subsistema | Tipos principales | Responsabilidad |
| :--- | :--- | :--- |
| **1. Topología congelada** (`topology`) | `NetRegistry`, `ModelConfig` (64B), `ModelInstance`, `PathRegistry`, `ModelGraphBuilder` | DAG multisubred inmutable (p. ej., `VisionEncoder → Projector → CausalDecoder`) con rutas canónicas `ParamPathId` y enlaces `PortEdgeBinding`. |
| **2. Pesos sin copias** (`weights`) | `WeightBank`, `ShardedWeightManifest`, `SafetensorsWeightSource`, `GgufWeightSource`, `AliasGroupVerifier` | Enlaces de pesos mapeados en memoria con protección ZIP-slip para fragmentos, verificación de pesos compartidos (tied weights) y vistas sin copias `WeightBufferView`. |
| **3. Estado CoW en ejecución** (`state`) | `ModelStateContainer`, `StateBank`, `StateEpochStamp` (32B), `StateBranchId` | Contenedor de estado Copy-on-Write (`Arc`) funcional puro con **`fork_branch` O(1)** en 4 ranuras centrales (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) más ranuras de trayectoria (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`). |
| **4. SSOT de precisión** (`precision`) | `PrecisionMapManager`, `PathPrecisionEntry` (64B), 14 `QuantRecipePreset`s, `KvCachePrecisionSpec` | Reglas de precisión mixta y cuantización por patrón glob (`PathGlobMatcher`), `QatStePolicy` y cumplimiento `GATE-07` de coordenadas en FP32. |
| **5. Adaptadores sin bloqueos** (`adapter`) | `AdapterBank`, `AdapterId`, `AdapterOverlayBinding`, `ParamTransform` | Superposiciones intercambiables en caliente de `LoRA`, `DoRA`, `QLoRA` y `Steering` + transformaciones ortogonales `WeightNorm`/`SpectralNorm`/`SemiStructured2To4` con **0 bytes de duplicación de pesos base**. |
| **6. Modalidad e integridad** (`modality`, `blake2b`) | `ModalityRouter`, `ModalityHash` (32B RFC 7693 `Blake2b256`), `ModalitySpanHeader` (48B), `ActionSafetyBounds` | Hashing direccionado por contenido para caché de prefijos multimodales y recorte seguro en hardware (cumplimiento `GATE-07` de FP32 para nubes de puntos 3D, vóxeles y bloques de acción robótica). |

> **Por qué importa `fork_branch` CoW en O(1)**: Durante la búsqueda Tree-of-Thought, los rollouts de Monte Carlo o la búsqueda por haz, clonar una caché KV de 4 GB o un estado recurrente SSM saturaría el ancho de banda de memoria. `StateBank::fork_branch` incrementa un contador de referencias `Arc` en nanosegundos; las páginas físicas solo se copian cuando una rama hija diverge y escribe un nuevo token.

#### Cómo se componen precisión, integridad y adaptadores sin copiar pesos

1. **`PrecisionMapManager` y 14 `QuantRecipePreset`s**: En lugar de dispersar llamadas `.to(bf16)` por el código del modelo, la Capa 4 vincula cada `ParamPathId` a una **`PathPrecisionEntry`** de 64 bytes (dtype de forward, dtype de acumulación, formato de almacenamiento de pesos y dtype de caché KV). `PathGlobMatcher` permite escribir reglas declarativas (p. ej., `"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`, mientras `GATE-07` fija incondicionalmente las coordenadas 3D y los bloques de acción robótica en `F32`).
2. **Integridad RFC 7693 `Blake2b256` y `ModalityHash`**: Tanto los fragmentos de pesos como las cargas multimodales (imágenes, fotogramas de audio, nubes de puntos 3D) se identifican mediante `Blake2b256` en Rust puro en resúmenes de 32 bytes. Cualquier cambio silencioso de bit en un checkpoint o un tensor de imagen distinto produce un hash diferente antes de lanzar un solo kernel.
3. **`AdapterBank` sin copias y `ScopedAdapterOverlay`**: Los adaptadores ajustados de `LoRA`, `DoRA`, `QLoRA` y `Steering` residen en un banco de instantáneas libre de bloqueos indexado por `AdapterId`. Adjuntar un adaptador a un pase forward crea un `ScopedAdapterOverlay` (`INV-5`: **0 bytes de copia de pesos base**), y los `ParamTransform` ortogonales (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`) se componen limpiamente encima.

### 1.2 Las más de 31 recetas de modelos integradas (`ArchitectureRegistry::with_builtins()`)

`ArchitectureRegistry::with_builtins()` incluye **31 implementaciones concretas de `ModelArchitectureRecipe`** que cubren más de 35 `model_type` de HuggingFace mediante un analizador JSON RFC 8259 sin crates externos (`HfConfig::from_json_str`):

| Modalidad / Paradigma | Estructuras de receta integradas (`synop_model::recipe`) | Familias de modelos soportadas (`model_type`) |
| :--- | :--- | :--- |
| **LLMs autorregresivos y frontera** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1/2/3/4, Qwen 2/2.5/3/4, Mistral, Mixtral, Gemma 1/2/3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Secuencias lineales, SSM e híbridos** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, híbrido Transformer-SSM, TTT-Linear / Titans, fragmentación dinámica H-Net |
| **Visión y multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, visión-lenguaje (`VLM` con `EncoderProjectorBridge`), Deformable DETR |
| **Difusión, flujo y DLM discreto** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (híbrido AR/difusión en 1 pasada), Diffusion-Gemma |
| **Audio y habla** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, transductores de streaming RNN-T, Codec-LMs de audio multicódigo (RVQ/FSQ) |
| **Modelos de mundo e IA física / robótica** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Modelos de mundo Cosmos / Genie / DIAMOND / V-JEPA2-AC, políticas robóticas VLA con `ActionSafetyBounds` |
| **3D, científico y neuromórfico** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, solucionadores EDP FNO-2D, Graph Transformers equivariantes GPS, Spikformer, SNN AELIF |

### 1.3 Paso a paso: carga de checkpoints y tokenizadores nativos en Rust

Cada carga de checkpoint sigue un **pipeline de verificación de 4 pasos sin pickle**:

1. **Analizar `config.json` y construir topología congelada**: Llama a `HfConfig::from_json_str` y `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)` para producir un `BuiltArchitecture` con `ParamPathId` canónicos y un `WeightKeyMapper` que traduce nombres de tensores de HuggingFace/GGUF a rutas de SynOP.
2. **Mapear pesos en memoria de forma segura**:
   - **Safetensors v1**: Abre archivos `.safetensors` únicos o fragmentados mediante `ShardedWeightManifest` + `SafetensorsWeightSource`. Cada nombre de archivo de fragmento pasa por `synop_hal::PathNormalizer` (bloqueando recorridos ZIP-slip `../`), y cada porción tensorial verifica límites y opcionalmente finitud.
   - **GGUF v3**: Abre archivos `.gguf` cuantizados mediante `GgufWeightSource` (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `BF16`, `F16`, `F32`). Los bloques permanecen empaquetados en su lugar dentro de `WeightBank`, sin expansión previa a float32.
3. **Verificar integridad y adjuntar adaptadores opcionales**: Calcula un resumen RFC 7693 `Blake2b256` de 32 bytes sobre cabeceras y tensores del checkpoint, verifica pesos compartidos mediante `AliasGroupVerifier` y registra adaptadores LoRA/DoRA en `AdapterBank` sin tocar los búferes de pesos base.
4. **Cargar un tokenizador nativo sin crates externos**: `TokenizerLoader` / `TokenizerRegistry` analiza de forma nativa el archivo `tokenizer.json` de HuggingFace para los tres algoritmos principales:
   - **`ByteLevelBpeTokenizer`** (GPT-2/Llama-3/Qwen/DeepSeek, usando `gpt2_byte_to_unicode`)
   - **`WordPieceTokenizer`** (BERT/BGE/E5, prefijos de continuación `##`)
   - **`UnigramTokenizer`** (segmentación Viterbi de SentencePiece / T5 / Gemma / XLM-R)

```python
import json
from synop import model

# 1. Build a live architecture from HuggingFace config.json
reg = model.ArchitectureRegistry.with_builtins()
cfg = model.HfConfig.from_json_str(json.dumps({
    "model_type": "llama", "architectures": ["LlamaForCausalLM"],
    "vocab_size": 32000, "hidden_size": 512, "intermediate_size": 1536,
    "num_hidden_layers": 4, "num_attention_heads": 8, "num_key_value_heads": 2,
}))
built = reg.build_from_config(cfg, seed=7)
print(f"Built {built.family_name}: {built.subnet_count} subnets, {built.param_count:,} params")

# 2. Load a native Rust tokenizer directly from HF tokenizer.json (zero tokenizers/Rust crate deps)
tok = model.Tokenizer.from_hf_tokenizer_json(json.dumps({
    "model": {"type": "WordPiece", "unk_token": "[UNK]", "continuing_subword_prefix": "##",
              "vocab": {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "synop": 3, "serve": 4, "##ing": 5}},
    "added_tokens": [{"id": 1, "content": "[CLS]", "special": True},
                     {"id": 2, "content": "[SEP]", "special": True}],
    "normalizer": {"lowercase": True},
}))
ids = tok.encode("SynOP serving", add_special_tokens=False)   # -> [3, 4, 5]
text = tok.decode(ids, skip_special_tokens=True)              # -> "synop serving"
```

---

## 2. Capa 5 — Motor de servicio en producción (`synop-serve`)

`synop-serve` orquesta las solicitudes entrantes mediante un pipeline determinista y sin bloqueos diseñado para maximizar la utilización de GPU/CPU manteniendo estrictos SLO de latencia TTFT (Time-To-First-Token) y TPOT (Time-Per-Output-Token).

```mermaid
flowchart LR
    REQ["Solicitudes entrantes<br/>(Texto / Imagen / Vídeo / Audio)"] --> SCH["Planificador de<br/>Continuous Batching"]
    SCH --> RAD["Caché Prefix Radix<br/>(KV de prompt compartido)"]
    SCH --> PKV["Asignador de bloques KV paginados<br/>(Cero fragmentación)"]
    SCH --> LORA["Enrutador Multi-LoRA<br/>(Adaptadores por solicitud)"]
    RAD & PKV & LORA --> EXEC["Motor de ejecución<br/>(Prefill / Decode / Desagregado)"]
    EXEC --> SPEC["Verificador especulativo<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Salida en streaming + Telemetría"]
```

### 2.1 Planificador de Continuous Batching (`core::sched` y `exec::gov_and_transport`)

El agrupamiento estático (static batching) obliga a las solicitudes rápidas a esperar a la secuencia más larga del lote, desperdiciando entre un 50% y un 80% de los FLOPs del acelerador. `ContinuousBatchScheduler` planifica con **granularidad de iteración (paso de token)**:

- **Prefill fragmentado mediante `TokenBudgetPlanner` de 48B**: Divide prompts largos (p. ej., 16k tokens) en fragmentos acotados (p. ej., 512–2048 tokens) y los empaqueta junto con los tokens activos de decode dentro de un único `StepSchedulePlan`. Esto evita que un solo prompt enorme bloquee el TPOT de decode del resto de usuarios.
- **Desalojo (`PreemptionCoordinator`)**: Cuando escasean las páginas KV, las secuencias de menor prioridad se desalojan aplicando una `PreemptionPolicy` configurable (intercambio de páginas a RAM del host o recálculo al reanudar) en lugar de hacer fallar todo el lote por OOM.
- **Gobernanza SLA multiinquilino (`AdmissionGovernanceController`)**: Impone presupuestos exactos **`TenantSlaPolicy` de 48 bytes** (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, peso de colas equitativas ponderadas `fair_share_weight` y `priority_tier`).

### 2.2 Caché KV paginada y cálculo de ahorro de memoria MLA (`core::kv` y `offload_kv`)

En lugar de reservar un búfer KV contiguo `[max_seq_len]` por solicitud (lo que desperdicia entre un 60% y un 80% de VRAM por fragmentación interna/externa), **`PagedKvPool`** divide la VRAM en bloques físicos de tamaño fijo descritos por **`KvBlockQuantDesc`** (48B, compatible con `F32`, `BF16`, `F16`, `FP8` y KV cuantizado). **`KvCacheManager`** mapea las posiciones lógicas de cada secuencia a `PagedBlockId` físicos mediante una `PagedKvBlockTable` protegida por guardas RAII **`PageLeaseGuard`** (que evitan use-after-free durante el decode asíncrono o el retroceso especulativo mediante **`KvRewindReceipt`** de 32B).

#### Cálculo concreto de memoria: GQA estándar frente a atención paginada MLA absorbida

Considera un modelo de 64 capas con `hidden_size = 5120`, `head_dim = 128`, caché KV en `BF16` (2 bytes/elem) y un **contexto de 32,768 tokens**:

| Arquitectura de atención | Kernel de servicio (`synop-compute`) | Bytes KV / token / capa | RAM KV total (1 sec. @ 32k) | Secuencias 32k simultáneas en pool KV de 48 GB |
| :--- | :--- | :--- | :---: | :---: |
| **MHA estándar** (`40` cabezas KV) | `paged_attention_splitk` | `2 × 40 × 128 × 2B = 20,480 B` | **42.9 GB** | 1 sec. |
| **GQA-8** (`8` cabezas KV, p. ej., Llama-3) | `paged_attention_splitk` | `2 × 8 × 128 × 2B = 4,096 B` | **8.59 GB** | 5 secs. |
| **MLA absorbida** (`d_c = 512`, `d_rope = 64`, DeepSeek V2/V3/V4) | `absorbed_mla_paged_attention` | `(512 + 64) × 2B = 1,152 B` | **2.42 GB** | **19 secs.** (3.6× sobre GQA, 17.8× sobre MHA) |
| **MLA absorbida + KV FP8** (`1B` / elem) | `absorbed_mla_paged_attention` | `(512 + 64) × 1B = 576 B` | **1.21 GB** | **39 secs.** |

Para contextos dispersos ultralargos (`MSA-2`), **`OffloadedSparseKvPrefetcher`** prepara asíncronamente páginas KV frías (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) desde la RAM del host antes de la atención usando tickets de anticipación (`LookaheadPrefetchTicket`).

### 2.3 Caché Prefix Radix (`core::prefix_radix`)

Los prompts de sistema compartidos, esquemas de herramientas, ejemplos few-shot y ramas Tree-of-Thought representan a menudo el 70–95% de los tokens del prompt. **`PrefixRadixCache`** almacena las páginas KV completadas en un árbol radix indexado por una **4-tupla `RadixEdgeKey` a prueba de colisiones**:

1. **Fragmento de IDs de tokens** (porción exacta de tokens alineada a página)
2. **`adapter_slot_id`** (impide que el adaptador LoRA A filtre estados KV cacheados al adaptador B)
3. **`ModalityHash` de 32 bytes (BLAKE2b-256)** (¡impide que dos imágenes o clips de audio distintos que comparten tokens marcadores `<image>` idénticos colisionen!)
4. **Etiqueta de precisión / cuantización KV**

Bajo presión de memoria, **`PrefixRadixCache`** posee **prioridad de desalojo OOM 8 (se desaloja PRIMERO)** mediante **`RadixEvictionGuard`**: los bloques de prefijo en caché no referenciados se reclaman de inmediato antes de desalojar cualquier solicitud activa.

### 2.4 Intercambio en caliente Multi-LoRA y cambio de pesos sin inanición (`exec::spec_and_lora`)

**`MultiLoraBatchDispatcher`** sirve docenas de ajustes finos de clientes dentro de un **único lote continuo** con **0 bytes de duplicación del modelo base**:
1. Fija una instantánea inmutable `Arc<AdapterOverlayBinding>` desde el `AdapterBank` de Capa 4.
2. Agrupa los tokens del lote por `adapter_slot_id` en descriptores POD de GPU exactos de **48 bytes `SgmvSegmentEntry`** (`SgmvBatchDescriptor`).
3. Ejecuta **1× GEMM base congelado compartido** (denso BF16/FP8 o cuantizado Q4/NVFP4) en todo el lote, y luego suma el delta de bajo rango `LoRA` / `DoRA` / `Steering` de cada segmento (`ΔW·x = (α/r) · B(A·x)`).

Cuando el postentrenamiento RL o CI publica nuevos pesos base, **`WeightHotSwapCoordinator`** cambia atómicamente la generación activa (`WeightSwapReceipt`, de 48B integrando un `HalEventToken` de 24B) sin interrumpir los flujos en curso.

### 2.5 Decodificación especulativa y por difusión en bloques (`exec::spec_and_lora` y `speculative_bridge`)

La decodificación autorregresiva está limitada por el ancho de banda de memoria (leer decenas de GB de pesos para generar 1 token). **`SpeculativeDecodeCoordinator`** (y **`FrontierSpeculativeBridge`**) transforman el decode en un paso de verificación por lotes limitado por cómputo usando cualquiera de los **8 modos `SpecDraftStrategy` integrados**:

- **`DSparkConfidence`** (`DSparkConfidenceDrafter` L3 + `HardwareAwareConfidenceScheduler`): Borrador semi-AR basado en RNN con compuertas de bajo rango que ajusta dinámicamente la longitud del borrador `K` según el roofline del hardware y la confianza de los tokens.
- **`DFlashBlockDiffusion`** (`DFlashBlockDiffusionDrafter` L3): Borrador no causal de difusión en bloque de 1 pasada con inyección multicapa de KV del modelo destino.
- **`MtpChain`** (`MtpModuleChain` L3): Cabezas nativas de Multi-Token Prediction de DeepSeek-V3 / Raon acopladas directamente al tronco del modelo destino.
- **`TiDarSelfDraft`**: Híbrido de 1 pasada con verificación causal + borrador bidireccional dentro de un único pase forward.
- Clásicos **`DraftModel`**, **`MedusaHeads`**, **`EagleTree`** y **`PromptNgram`** (borrador por búsqueda para edición de código y RAG).

#### Garantía matemática de muestreo por rechazo sin pérdidas

Dados `K` tokens borrador `x_1, …, x_K` muestreados de la distribución borrador `q(x)` y una única pasada forward por lotes del modelo destino que produce `p(x_1), …, p(x_{K+1})`:
- Para cada posición `i = 1..K`, extrae un uniforme determinista `u_i ~ Uniform(0, 1)` de **`Philox4x32`** sin estado (`StatelessTokenSampler`) y acepta `x_i` si y solo si `u_i <= min(1, p(x_i) / q(x_i))`.
- En el primer rechazo `j`, muestrea un token de corrección residual a partir de `norm(max(0, p(x) - q(x)))` y **rebobina atómicamente TANTO `KvCacheManager` (`KvRewindReceipt`) COMO `PagedStatePool` (reversión de instantánea CoW SSM/SNN)** hasta la posición `j`.
- **Teorema matemático**: El flujo de tokens resultante es **demostrablemente idéntico en distribución** al muestreo directo desde el modelo destino en solitario: cero degradación de calidad, con una mejora de 2–4× en el rendimiento de decode.

#### Elección de la estrategia especulativa adecuada (`SpecDraftStrategy`)

| Estrategia | Parámetros / memoria extra | ¿Requiere checkpoint borrador separado? | Mejor carga de trabajo y régimen de lote |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Pequeño borrador RNN con compuertas | Sí (borrador ligero) | Chat LLM interactivo general (`batch 1–16`); `HardwareAwareConfidenceScheduler` autoadapta `K` por token. |
| **`DFlashBlockDiffusion`** | Cabeza ligera de bloque no causal | Sí (borrador de difusión en bloque) | Razonamiento / generación larga CoT donde 8–16 tokens borrador paralelos amortizan pesos pesados del destino. |
| **`MtpChain`** | Cabezas nativas de proyección MTP | No (incluido en DeepSeek-V3 / Raon) | Aceleración nativa sin configuración extra cuando el checkpoint base ya incluye pesos `MtpDepthHead`. |
| **`TiDarSelfDraft`** | 0 parámetros extra | No (autoborrador en 1 pasada) | Modelos híbridos AR/difusión (`TiDARRecipe`) que verifican tokens previos mientras redactan el siguiente bloque simultáneamente. |
| **`DraftModel`** | Modelo compañero pequeño (p. ej., 1B para 70B) | Sí (requiere mismo tokenizador) | Decodificación especulativa clásica cuando existe un modelo hermano pequeño en la misma familia. |
| **`EagleTree` / `MedusaHeads`** | Árbol a nivel de características / multicabezas | Sí (cabezas entrenadas) | Alta aceptación en tareas de programación/matemática a baja temperatura mediante verificación en árbol (`SpecTreeCandidate`). |
| **`PromptNgram`** | 0 parámetros extra | No | Edición de código, resumen RAG y reescritura documental donde los tokens de salida copian fragmentos directamente del prompt. |

### 2.6 Controles de decodificación y observabilidad sin bloqueos (`core::decode`, `exec::telemetry`)

- **Muestreo determinista y restricciones gramaticales**: `StatelessTokenSampler` (`Philox4x32` garantiza salidas invariantes al tamaño del lote), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, `TypicalLogitsWarper`, `EpsilonLogitsWarper`, `EtaLogitsWarper`), **`GrammarBitmaskFsm` de 32× `BitPackedWord`** para decodificación restringida JSON/regex sin sobrecarga, `StopCriteriaEvaluator` y `ByteVocabDetokenizer` UTF-8 en streaming.
- **Telemetría sin bloqueos**: `LiveTelemetrySidecar` recopila cuantiles de latencia **`LockFreeHdrHistogram`** de 256 cubetas (p50/p95/p99 de TTFT y TPOT) sobre un anillo Vyukov MPSC **`BoundedTelemetryRing`** (`KvLayerTelemetryRec` de 32B) y expone **`ServingSloSnapshot`** para autoescaladores y `synop-inspect`.

### 2.7 Traza paso a paso: una iteración completa del motor

Para ver cómo se engranan todos los subsistemas de la Capa 5 sin bloqueos ni pausas, sigue un único paso a escala de milisegundos dentro de `ServingEngine`:

1. **Admisión y verificación de SLA**: Las solicitudes entrantes llegan a `EngineCoreQueue` y pasan por `AdmissionGovernanceController::admit`, que hace cumplir los pesos WFQ por inquilino de `TenantSlaPolicy`, los límites en vuelo y los topes de páginas KV (`FLAG_REJECT_ON_SLO_BREACH` o `FLAG_ALLOW_PREEMPT`).
2. **Búsqueda en Prefix Radix**: Para cada solicitud recién admitida, `PrefixRadixCache::match_prefix` recorre el árbol radix de 4-tuplas `(tokens, adapter_slot_id, mm_hash, kv_precision)` y adjunta los `PagedBlockId` físicos existentes directamente a la `PagedKvBlockTable` de la secuencia, ahorrando el 100% del cómputo de prefill en las páginas coincidentes.
3. **Planificación de iteración**: `ContinuousBatchScheduler::plan_next_step` usa `TokenBudgetPlanner` para empaquetar `(tokens activos de decode) + (porciones fragmentadas de prefill)` en un único `StepSchedulePlan`. Si `PagedKvPool` no puede satisfacer nuevos préstamos de página, `RadixEvictionGuard` reclama primero páginas de prefijo inactivas de Prioridad 8; solo si los bloques libres siguen siendo insuficientes, `PreemptionCoordinator` desaloja la secuencia en ejecución de menor prioridad.
4. **Ejecución por lotes + Multi-LoRA SGMV**: El motor de ejecución corre **1× pasada del modelo base congelado** (en cubetas CUDA Graph mediante `DecodeGraphBucketRunner` para lotes de decode, o `flash_attn_varlen` para prefill irregular) mientras `MultiLoraBatchDispatcher` superpone al vuelo los deltas `SgmvSegmentEntry` por solicitud.
5. **Verificación especulativa y reversión atómica**: Si la especulación está activa, `SpeculativeDecodeCoordinator` verifica `K` tokens borrador en una pasada forward, ejecuta el muestreo por rechazo sin estado `Philox4x32` y rebobina atómicamente tanto `KvCacheManager` (`KvRewindReceipt`) como `PagedStatePool` (para modelos híbridos SSM/SNN) si se rechaza el token `j < K`.
6. **Filtro gramatical, detokenización y streaming**: `GrammarBitmaskFsm` enmascara los tokens inválidos antes de que `StatelessTokenSampler` seleccione el siguiente token, `StopCriteriaEvaluator` comprueba secuencias EOS/de parada, `ByteVocabDetokenizer` emite UTF-8 válido incrementalmente en un `TokenStreamFrame` de 32 bytes sobre `ServingTransportPort`, y `LiveTelemetrySidecar` registra la latencia del paso sin bloquear la ruta crítica.

---

## 3. Los 6 paradigmas de servicio (`exec::pipeline` y `exec::disagg`)

`PipelineRegistry` expone un trait uniforme `ServingPipeline` (`0 E0191`) a través de seis paradigmas de despliegue en producción:

| # | Paradigma de servicio | Pipeline / primitivas integradas | Receta concreta de despliegue |
| :-: | :--- | :--- | :--- |
| **1** | **Streaming autorregresivo de tokens** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLMs y VLMs; habilita prefill fragmentado (`TokenBudgetPlanner`), KV paginado FP8/BF16, caché de prefijos para prompts de sistema y borradores `MtpChain`/`DSparkConfidence`. |
| **2** | **Eliminación iterativa de ruido / flujo y difusión discreta** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | DiT de imagen/vídeo, Flux, SD3 Rectified Flow, generadores DMD2/sCM de 1–4 pasos; fija semillas `Philox4x32` por solicitud para reproducibilidad en pasos CFG por lotes. |
| **3** | **Audio / habla, rollouts de mundo y control en tiempo real** | `AutoregressivePipeline` (Encoder-Decoder/Codec-LM), `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + parada de emergencia ante NaN) | ASR en streaming Whisper/Conformer-RNNT, rollouts latentes Cosmos/Genie, o bucles de control robótico VLA a 10–500 Hz con SLAs estrictos de microsegundos monitorizados por `LockFreeHdrHistogram`. |
| **4** | **Lotes de embeddings y reordenamiento (reranking)** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + normalización L2) | Encoders bidireccionales BERT, XLM-R, BGE y E5 de alto rendimiento; desactiva la asignación KV (`total_blocks = 0`) y maximiza el empaquetado irregular `flash_attn_varlen`. |
| **5** | **Prefill / Decode desagregado** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `KvTransferBackend`, `CoalescedPageRun` (32B), `handle_peer_abort` | Un **Pool de Prefill** dedicado (limitado por cómputo, altos TFLOPS) transmite secuencias coalescentes de páginas KV capa por capa a un **Pool de Decode** (limitado por ancho de banda, alta capacidad HBM); los abortos de pares liberan préstamos limpiamente sin fallos en cascada. |
| **6** | **Binario único en Edge / Móvil / Videojuegos** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (`TokenStreamFrame` de 32B) | Binario único sin dependencias en CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM y Unreal Engine 5 (`-fno-exceptions -fno-rtti`). |

#### Inmersión profunda: Prefill/Decode desagregado y seguridad en tiempo real estricto

- **Servicio desagregado (`exec::disagg`)**: Los prompts largos están limitados por cómputo mientras que el decode está limitado por ancho de banda HBM. Separarlos en pools dedicados de Prefill (`DisaggRole::Prefill`) y Decode (`DisaggRole::Decode`) impide que las ráfagas de TTFT degraden el TPOT. `DisaggregatedKvTransferPort` fusiona índices de página contiguos en descriptores **`CoalescedPageRun`** de 32 bytes, verifica concesiones remotas de slabs (`VerifiedRemoteSlabGrant`) y transmite capas KV de forma asíncrona sobre `KvTransferBackend` (RDMA/NVLink/IPC/InProcess). Si un par cae a mitad del vuelo, `handle_peer_abort` devuelve un `PeerAbortReport` y libera de manera determinista todos los bloques prestados.
- **Control VLA y robótica en tiempo real estricto (`RealtimeControlPipeline`)**: En bucles de control físico de 10–500 Hz, salidas `NaN` silenciosas o deltas de par sin recortar son físicamente peligrosos. `RealtimeControlPipeline` aplica SLAs de plazos en microsegundos, recorta cada bloque de acción predicho mediante **`ActionSafetyBounds`** (`lower`, `upper` y `max_abs_delta` por paso) y dispara una parada de emergencia determinista a velocidad cero ante cualquier tensor no finito.
- **Salida estructurada restringida (`GrammarBitmaskFsm`)**: Construida a partir de conjuntos de bits `BitPackedWord` de 32× Capa 0, `GrammarBitmaskFsm` aplica máscaras exactas de esquema JSON o gramática de llamadas a herramientas directamente a los logits en microsegundos, sin backtracking de regex en Python ni sincronizaciones extra host-dispositivo.

---

## 4. Ejemplos funcionales de extremo a extremo

### 4.1 Python: KV paginado + caché Prefix Radix de 4-tupla + Continuous Batching + muestreo

```python
import synop
from synop import model, serve

# 1. Configure Paged KV Pool (4 tokens/page, 2 KV heads, head_dim=16, 2 layers)
qdesc = serve.KvBlockQuantDesc.dense_f32(page_size_tokens=4, num_kv_heads=2, head_dim=16, num_layers=2)
pool = serve.PagedKvPool(qdesc, total_blocks=64)
kvm = serve.KvCacheManager(pool, qdesc)
radix = serve.PrefixRadixCache(pool, qdesc, max_cached_pages=32)

# 2. Insert a shared multimodal prefix with collision-proof 4-tuple key (tokens + adapter + BLAKE2b hash)
prompt = [10, 20, 30, 40, 50, 60, 70, 80]
img_hash = model.modality_hash("vision", 1, [1, 3, 224, 224], synop.StorageFormat.dense(synop.float32), b"img_bytes")
radix.insert_prompt_pages(prompt, adapter_slot_id=1, mm_hash=img_hash)
hit = radix.match_prefix(prompt, adapter_slot_id=1, mm_hash=img_hash)
assert hit["matched_pages"] == 2 and hit["matched_tokens"] == 8

# 3. Schedule iteration-level chunked prefill + decode
sched = serve.ContinuousBatchScheduler()
req_id, seq_id = sched.submit_request(prompt, max_new_tokens=32)
plan = sched.plan_next_step()
assert not plan["is_empty"] and plan["prefill_chunks"] == 1
sched.commit_step_progress(seq_id, prompt_tokens_advanced=8, decode_tokens_added=0, allocated_kv_pages=2, finished=False)

# 4. Deterministic batch-invariant Philox4x32 sampling + stop criteria
sampler = serve.StatelessTokenSampler(seed=1234)
params = serve.SamplingParams.stochastic(seed=77, temperature=0.8, top_k=40, top_p=0.95, max_new_tokens=32)
out = sampler.sample_step([0.1, 3.5, 1.2, -0.5], params, seq_id=seq_id, step_index=0, eos_token_ids=[2])
print(f"req={req_id} sampled token={out['token_id']} logprob={out['logprob']:.4f} stop={out['stop_reason']}")

# 5. Robotics / VLA safety bounds clamping (GATE-07 FP32 coordinate guarantee)
bounds = model.ActionSafetyBounds(lower=[-1.0, -2.0], upper=[1.0, 2.0], max_abs_delta=0.5)
raw_action = synop.Tensor.from_list([0.0, 0.0, 5.0, -5.0], [2, 2])
safe_action = bounds.clamp_action_chunk(raw_action)  # step-1 delta clamped to [+0.5, -0.5]
```

### 4.2 Rust: Composición de `ServingEngine` con Multi-LoRA y verificación especulativa

```rust
use std::sync::Arc;
use synop_model::{AdapterBank, ArchitectureRegistry, HfConfig};
use synop_serve::{
    AdmissionGovernanceController, KvBlockQuantDesc, KvCacheManager, LiveTelemetrySidecar,
    MultiLoraBatchDispatcher, PagedKvPool, PrefixRadixCache, SamplingParams, ServingEngine,
    StatelessTokenSampler, TenantSlaPolicy,
};

fn build_serving_stack(cfg_json: &str) -> Result<(), Box<dyn std::error::Error>> {
    let cfg = HfConfig::from_json_str(cfg_json)?;
    let _arch = ArchitectureRegistry::with_builtins().build_from_config(&cfg, 42)?;

    // Paged KV allocator + OOM-priority-8 Prefix Radix Cache
    let qdesc = KvBlockQuantDesc::dense_f32(16, cfg.num_key_value_heads as u16, 64, cfg.num_hidden_layers as u16)?;
    let pool = Arc::new(PagedKvPool::new(qdesc, 2048)?);
    let _kvm = Arc::new(KvCacheManager::new(pool.clone(), qdesc));
    let _radix = Arc::new(PrefixRadixCache::new(pool, qdesc, 1024));

    // Multi-tenant SLA governance + Multi-LoRA SGMV router + Stateless Philox sampler
    let gov = AdmissionGovernanceController::new();
    gov.set_tenant_policy(TenantSlaPolicy {
        ttft_slo_us: 250_000, tpot_slo_us: 25_000, max_in_flight_reqs: 128,
        ..TenantSlaPolicy::default_policy(1)
    })?;
    let adapters = Arc::new(AdapterBank::new());
    let telemetry = Arc::new(LiveTelemetrySidecar::default());
    let _lora_router = MultiLoraBatchDispatcher::new(adapters, 16, Some(telemetry));
    let _sampler = StatelessTokenSampler::new(1337);
    let _default_params = SamplingParams::greedy(128);
    let _ = core::any::type_name::<ServingEngine>();
    Ok(())
}
```

---

## 5. Lista de verificación para el ajuste de configuración en producción

| Parámetro | Punto de partida recomendado | Compromiso de ajuste |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (predominio de decode) o `32` (prefill de contexto largo) | Páginas más pequeñas minimizan el desperdicio final y mejoran la granularidad de aciertos en caché de prefijos; páginas más grandes mejoran la coalescencia de memoria en `paged_attention_splitk`. |
| **Precisión KV (`KvBlockQuantDesc`)** | Base `BF16` → `FP8` (`E4M3FN`) para contextos ≥32k | Reduce a la mitad la VRAM KV y duplica el máximo de secuencias simultáneas; valida la perplejidad en evaluaciones needle-in-a-haystack antes de activarlo. |
| **Presupuesto de prefill fragmentado (`TokenBudgetPlanner`)** | `1024–2048` tokens/paso (interactivo) / `4096+` (lote offline) | Presupuestos menores ajustan el TPOT p99 de decode durante llegadas de prompts largos; presupuestos mayores elevan la utilización de TFLOPS en prefill. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` de los bloques de `PagedKvPool` | Es seguro dimensionarlo de manera agresiva porque el desalojo de Prioridad 8 reclama bloques de prefijo inactivos automáticamente antes de cualquier desalojo de solicitudes. |
| **Anticipación especulativa (`max_draft_tokens`)** | `4–6` (`MtpChain` / `DSparkConfidence`) u `8–16` (`DFlashBlockDiffusion`) | Auméntalo cuando el tamaño de lote sea pequeño (1–8, limitado por ancho de banda); redúcelo o regúlalo automáticamente mediante `HardwareAwareConfidenceScheduler` en lotes grandes (32+). |
| **Cubetas CUDA Graph (`DecodeGraphBucketRunner`)** | Potencias de 2 (`1, 2, 4, 8, 16, 32, 64`) | Elimina la sobrecarga de lanzamiento desde CPU en decode de lotes pequeños manteniendo acotada la huella VA del pool privado. |

#### Fórmula paso a paso para dimensionar la capacidad del pool KV

Antes de desplegar un modelo en producción, dimensiona `PagedKvPool::new(qdesc, total_blocks)` a partir de tu presupuesto de memoria de hardware en lugar de adivinar:

1. **Calcula la VRAM KV disponible**:
   ```text
   KV_Budget_Bytes = Total_GPU_VRAM - Model_Weight_Bytes - LoRA_Bank_Bytes - Activation_And_Graph_Headroom (typically 2–4 GB)
   ```
2. **Calcula los bytes exactos por página KV** (`qdesc.block_bytes` para GQA estándar, o el tamaño de página latente comprimida para MLA):
   ```text
   Block_Bytes_GQA = 2 (K & V) * num_layers * page_size_tokens * num_kv_heads * head_dim * dtype_bytes
   Block_Bytes_MLA = num_layers * page_size_tokens * (d_c + d_rope) * dtype_bytes
   ```
3. **Deriva `total_blocks` y la capacidad máxima simultánea de tokens**:
   ```text
   total_blocks       = floor(KV_Budget_Bytes / Block_Bytes)
   max_kv_tokens_pool = total_blocks * page_size_tokens
   ```
4. **Establece límites de protección**: Configura `max_cached_pages` de `PrefixRadixCache` al `25–50%` de `total_blocks`, fija `max_kv_pages` por inquilino en `TenantSlaPolicy` y monitoriza `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics` bajo carga pico sintética antes de abrir tráfico de producción.

*Ejemplo (RTX 6000 Ada de 48 GB sirviendo un modelo 8B BF16 GQA-8, 32 capas, `head_dim = 128`, `page_size_tokens = 16`, KV `BF16`)*:
- Pesos (`16 GB`) + margen (`4 GB`) dejan `28 GB` para la caché KV.
- `Block_Bytes_GQA = 2 * 32 * 16 * 8 * 128 * 2B = 2,097,152 B` (exactamente **2 MiB / página**).
- `total_blocks = 28 GiB / 2 MiB = 14,336 pages` → **`229,376` tokens KV simultáneos** (p. ej., 56 usuarios simultáneos con contexto de 4k, o >110 usuarios con KV FP8).

---

## 6. Manual de solución de problemas comunes en servicio

| Síntoma | Causa raíz probable | Solución concreta en `synop-serve` |
| :--- | :--- | :--- |
| **OOM en el pool KV / picos repentinos de desalojo** | `PagedKvPool` subdimensionado para ráfagas de `max_new_tokens`, o `PageLeaseGuard`s filtrados en streams abortados. | Cambia los bloques KV a `FP8` (o usa MLA `absorbed_mla_paged_attention`), limita `max_kv_pages` por inquilino en `TenantSlaPolicy` y verifica que `KvCacheManager::used_pages` vuelva a 0 tras descartar el stream. |
| **Latencia de cola en prefill (picos de TTFT p99)** | Prompts de varios miles de tokens sin fragmentar bloqueando iteraciones de decode, o fallos de caché en prompts de sistema compartidos. | Habilita el prefill fragmentado mediante `TokenBudgetPlanner` (presupuesto de `1024–2048` tokens) y comprueba la tasa de aciertos de `PrefixRadixCache` (`PrefixCacheMetrics`); verifica que los prompts de sistema se alineen limpiamente en fronteras `page_size_tokens`. |
| **Discordancia de rango LoRA / ranura de adaptador** | El `adapter_slot_id` solicitado no está registrado en `AdapterBank`, o el rango LoRA `r` excede el búfer de segmento configurado en el despachador. | Inspecciona las ranuras activas de `MultiLoraBatchDispatcher`, confirma que `AdapterId::as_overlay_tag()` coincida con `AdapterLayerWeights` cargado y asegura que `max_active_adapters_per_batch` cubra el número de inquilinos simultáneos. |
| **Baja tasa de aceptación especulativa (< 40%)** | Cambio de dominio entre borrador y modelo destino, temperatura de muestreo alta (`T > 1.0`), o saturación de lote grande donde el coste de verificación supera el ahorro. | Habilita `HardwareAwareConfidenceScheduler` (`DSparkConfidence`) para reducir automáticamente la longitud del borrador `K` en tokens de baja confianza, cambia a `MtpChain`/`DFlashBlockDiffusion` dentro de la distribución, o desactiva la especulación por encima del tamaño de lote 32. |
| **Ineficiencia de caché de prefijos (0% tasa de aciertos)** | Marcas de tiempo o UUID dinámicos colocados en el token 0 del prompt de sistema, o `ModalityHash` / `adapter_slot_id` discordantes en `RadixEdgeKey`. | Mueve los metadatos dinámicos por solicitud al **final** del prompt para que las instrucciones estáticas permanezcan alineadas al prefijo, y verifica que las entradas de `modality_hash` sean deterministas para imágenes idénticas. |
| **Bloqueos del pool desagregado tras caída de un worker** | Préstamo remoto de transferencia KV obsoleto dejado abierto cuando un par de prefill o decode se desconecta a mitad de la transferencia. | Asegura que los monitores de salud de transporte invoquen `DisaggregatedKvTransferPort::handle_peer_abort` para inspeccionar `PeerAbortReport` y reclamar de inmediato las páginas huérfanas de `InFlightKvTransfer`. |

---

## 7. Lista de verificación rápida (Capas 4–5)

Ejecuta estas pruebas aisladas en CPU para verificar las 31 recetas de modelos, los tokenizadores, las bifurcaciones de estado CoW, los pools KV paginados, los árboles radix de prefijos, el despacho Multi-LoRA, la verificación especulativa y la gobernanza del servicio:

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```

---

Para bindings de servicio en C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin y Android/iOS, consulta [08 — Interoperabilidad políglota y motores de videojuegos](08-polyglot-interop-and-engines.md). Para pipelines de postentrenamiento RL que intercambian pesos actualizados en caliente dentro de `ServingEngine`, consulta [05 — RL universal y postentrenamiento](05-universal-rl-and-post-training.md).
