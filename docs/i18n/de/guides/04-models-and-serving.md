# 04 — Modelle & Hochdurchsatz-Serving (`synop-model` & `synop-serve`)

Die Schichten 4 und 5 setzen die neuronalen Bausteine aus Schicht 3 zu **31+ produktiven Modellarchitekturen** (`synop-model`) zusammen und führen sie in einer rein Rust-basierten, von externen Abhängigkeiten freien Serving-Engine (`synop-serve`) über **6 Inferenzparadigmen** hinweg aus. Beide Crates erzwingen eine strikte architektonische Trennung (`INV-5`): **keine Trainingsschleifen, keine Optimizer und keine fest codierten Geräteverzweigungen**, sodass exakt derselbe Serving-Code identisch auf CPU, NVIDIA-GPUs, Apple Metal UMA, Vulkan und Out-of-Tree-(OOT)-Beschleunigern läuft.

---

## 1. Schicht 4 — Modellorganisation & Laufzeitzustand (`synop-model`)

### 1.1 Strikte 3-Wege-Trennung: Topologie vs. Gewichte vs. CoW-Laufzeitzustand

Herkömmliche ML-Codebasen kleben Graphstruktur, Gewichtstensoren, KV-Caches und LoRA-Patches an ein einziges mutierbares `nn.Module`-Objekt — was Beam Search, Multi-Tenant-Adapter und unterbrechungsfreies Neuladen von Gewichten fehleranfällig macht. `synop-model` zerlegt jedes Modell in **sechs orthogonale Subsysteme** (alle `#![forbid(unsafe_code)]`):

| Subsystem | Kerntypen | Zuständigkeit |
| :--- | :--- | :--- |
| **1. Eingefrorene Topologie** (`topology`) | `NetRegistry`, `ModelConfig` (64B), `ModelInstance`, `PathRegistry`, `ModelGraphBuilder` | Unveränderlicher Multi-Subnet-DAG (z. B. `VisionEncoder → Projector → CausalDecoder`) mit kanonischen `ParamPathId`-Pfaden und `PortEdgeBinding`s. |
| **2. Zero-Copy-Gewichte** (`weights`) | `WeightBank`, `ShardedWeightManifest`, `SafetensorsWeightSource`, `GgufWeightSource`, `AliasGroupVerifier` | Speicherabgebildete Gewichtsbindungen mit ZIP-Slip-Shard-Schutz, Prüfung geteilter Gewichte (Tied Weights) und Zero-Copy-`WeightBufferView`s. |
| **3. CoW-Laufzeitzustand** (`state`) | `ModelStateContainer`, `StateBank`, `StateEpochStamp` (32B), `StateBranchId` | Rein funktionaler Copy-on-Write-(`Arc`)-Zustandscontainer mit **O(1)-`fork_branch`** über 4 Kern-Slots (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) plus Trajektorien-Slots (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`). |
| **4. Präzisions-SSOT** (`precision`) | `PrecisionMapManager`, `PathPrecisionEntry` (64B), 14 `QuantRecipePreset`s, `KvCachePrecisionSpec` | Per-Glob-Regeln für Mixed Precision & Quantisierung (`PathGlobMatcher`), `QatStePolicy` und `GATE-07`-FP32-Koordinatendurchsetzung. |
| **5. Lock-freie Adapter** (`adapter`) | `AdapterBank`, `AdapterId`, `AdapterOverlayBinding`, `ParamTransform` | Hot-swap-fähige `LoRA`-, `DoRA`-, `QLoRA`- und `Steering`-Overlays + orthogonale `WeightNorm`/`SpectralNorm`/`SemiStructured2To4`-Transformationen mit **0 Byte Duplizierung der Basisgewichte**. |
| **6. Modalität & Integrität** (`modality`, `blake2b`) | `ModalityRouter`, `ModalityHash` (32B RFC 7693 `Blake2b256`), `ModalitySpanHeader` (48B), `ActionSafetyBounds` | Inhaltsadressiertes Hashing für multimodales Prefix-Caching und hardwaresicheres Clamping (`GATE-07`-FP32-Durchsetzung für 3D-Punktwolken, Voxel und robotische Action-Chunks). |

> **Warum O(1)-CoW-`fork_branch` entscheidend ist**: Bei Tree-of-Thought-Suche, Monte-Carlo-Rollouts oder Beam Search würde das Klonen eines 4-GB-KV-Caches oder rekurrenten SSM-Zustands die Speicherbandbreite sättigen. `StateBank::fork_branch` erhöht lediglich einen `Arc`-Referenzzähler in Nanosekunden; physische Seiten werden erst dann kopiert, wenn ein Kindzweig divergiert und ein neues Token schreibt.

#### Wie Präzision, Integrität und Adapter ohne Kopieren von Gewichten zusammenspielen

1. **`PrecisionMapManager` & 14 `QuantRecipePreset`s**: Statt `.to(bf16)`-Aufrufe quer durch den Modellcode zu verstreuen, bindet Schicht 4 jede `ParamPathId` an einen 64-Byte-**`PathPrecisionEntry`** (Vorwärts-Dtype, Akkumulations-Dtype, Gewichtsspeicherformat und KV-Cache-Dtype). Mit `PathGlobMatcher` formulieren Sie deklarative Regeln (z. B. `"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`, während `GATE-07` 3D-Koordinaten und robotische Action-Chunks bedingungslos auf `F32` fixiert).
2. **RFC-7693-`Blake2b256`-Integrität & `ModalityHash`**: Sowohl Gewichts-Shards als auch multimodale Nutzdaten (Bilder, Audio-Frames, 3D-Punktwolken) werden per reinem Rust-`Blake2b256` zu 32-Byte-Digests gehasht. Jeder stille Bitflip in einem Checkpoint oder ein verwechselter Bildtensor erzeugt einen anderen Hash, noch bevor ein einziger Kernel startet.
3. **Zero-Copy-`AdapterBank` & `ScopedAdapterOverlay`**: Feingetunte `LoRA`-, `DoRA`-, `QLoRA`- und `Steering`-Adapter liegen in einer lock-freien Snapshot-Bank, indiziert über `AdapterId`. Das Anhängen eines Adapters an einen Vorwärtspass erzeugt ein `ScopedAdapterOverlay` (`INV-5`: **0 Byte Kopie der Basisgewichte**), und orthogonale `ParamTransform`s (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`) lassen sich sauber darüber komponieren.

### 1.2 Alle 31+ integrierten Modellrezepte (`ArchitectureRegistry::with_builtins()`)

`ArchitectureRegistry::with_builtins()` umfasst **31 konkrete `ModelArchitectureRecipe`-Implementierungen**, die über einen abhängigkeitsfreien RFC-8259-JSON-Parser (`HfConfig::from_json_str`) mehr als 35 HuggingFace-`model_type`s abdecken:

| Modalität / Paradigma | Integrierte Rezept-Structs (`synop_model::recipe`) | Unterstützte Modellfamilien (`model_type`) |
| :--- | :--- | :--- |
| **Autoregressive LLMs & Frontier** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1/2/3/4, Qwen 2/2.5/3/4, Mistral, Mixtral, Gemma 1/2/3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Lineare, SSM- & hybride Sequenzen** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Hybrid Transformer-SSM, TTT-Linear / Titans, H-Net dynamisches Chunking |
| **Vision & Multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, Vision-Language (`VLM` mit `EncoderProjectorBridge`), Deformable DETR |
| **Diffusion, Flow & diskrete DLM** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (1-Pass Hybrid AR/Diffusion), Diffusion-Gemma |
| **Audio & Sprache** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, RNN-T Streaming-Transducer, Multi-Codebook Audio-Codec-LMs (RVQ/FSQ) |
| **World & Physical AI / Robotik** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Cosmos / Genie / DIAMOND / V-JEPA2-AC Weltmodelle, VLA-Robotik-Policies mit `ActionSafetyBounds` |
| **3D, Wissenschaft & Neuromorph** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, Instant-NGP HashGrid NeRF, FNO-2D-PDE-Solver, GPS äquivariante Graph-Transformer, Spikformer, AELIF SNN |

### 1.3 Schritt-für-Schritt: Checkpoints laden & native Rust-Tokenizer

Jedes Laden eines Checkpoints folgt einer **Zero-Pickle-, 4-stufigen Verifikationspipeline**:

1. **`config.json` parsen & eingefrorene Topologie bauen**: Rufen Sie `HfConfig::from_json_str` und `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)` auf, um eine `BuiltArchitecture` mit kanonischen `ParamPathId`s sowie einem `WeightKeyMapper` zu erhalten, der HuggingFace-/GGUF-Tensornamen auf SynOP-Pfade abbildet.
2. **Gewichte sicher per `mmap` einbinden**:
   - **Safetensors v1**: Öffnen Sie einzelne oder geshardete `.safetensors`-Dateien über `ShardedWeightManifest` + `SafetensorsWeightSource`. Jeder Shard-Dateiname durchläuft `synop_hal::PathNormalizer` (blockiert `../`-ZIP-Slip-Traversal), und jeder Tensor-Slice wird bereichsgeprüft sowie optional auf Endlichkeit verifiziert.
   - **GGUF v3**: Öffnen Sie quantisierte `.gguf`-Dateien über `GgufWeightSource` (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `BF16`, `F16`, `F32`). Blöcke bleiben direkt gepackt in der `WeightBank` — keine vorab erfolgende Expansion auf Float32.
3. **Integrität prüfen & optionale Adapter anhängen**: Berechnen Sie einen 32-Byte-RFC-7693-`Blake2b256`-Digest über Checkpoint-Header/Tensoren, prüfen Sie geteilte Gewichte über `AliasGroupVerifier` und registrieren Sie LoRA-/DoRA-Adapter in der `AdapterBank`, ohne Basisgewichtspuffer anzutasten.
4. **Nativen Zero-Crate-Tokenizer laden**: `TokenizerLoader` / `TokenizerRegistry` parst HuggingFace-`tokenizer.json` nativ für alle drei großen Algorithmen:
   - **`ByteLevelBpeTokenizer`** (GPT-2/Llama-3/Qwen/DeepSeek mittels `gpt2_byte_to_unicode`)
   - **`WordPieceTokenizer`** (BERT/BGE/E5, `##`-Fortsetzungspräfixe)
   - **`UnigramTokenizer`** (SentencePiece / T5 / Gemma / XLM-R Viterbi-Segmentierung)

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

## 2. Schicht 5 — Produktive Serving-Engine (`synop-serve`)

`synop-serve` orchestriert eingehende Anfragen über eine deterministische, lock-freie Pipeline, die auf maximale GPU-/CPU-Auslastung bei strikter Einhaltung von TTFT- (Time-To-First-Token) und TPOT- (Time-Per-Output-Token) Latenz-SLOs ausgelegt ist.

```mermaid
flowchart LR
    REQ["Eingehende Anfragen<br/>(Text / Bild / Video / Audio)"] --> SCH["Continuous-Batching-<br/>Scheduler"]
    SCH --> RAD["Prefix-Radix-Cache<br/>(Geteiltes Prompt-KV)"]
    SCH --> PKV["Paged-KV-Blockallokator<br/>(Null Fragmentierung)"]
    SCH --> LORA["Multi-LoRA-Router<br/>(Adapter pro Anfrage)"]
    RAD & PKV & LORA --> EXEC["Ausführungs-Engine<br/>(Prefill / Decode / Disaggregiert)"]
    EXEC --> SPEC["Spekulativer Verifier<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Streaming-Ausgabe + Telemetrie"]
```

### 2.1 Continuous-Batching-Scheduler (`core::sched` & `exec::gov_and_transport`)

Statisches Batching zwingt schnelle Anfragen dazu, auf die längste Sequenz im Batch zu warten, und verschwendet 50–80 % der Beschleuniger-FLOPs. `ContinuousBatchScheduler` plant auf **Iterations-(Token-Schritt-)Granularität**:

- **Chunked Prefill via 48B `TokenBudgetPlanner`**: Zerlegt lange Prompts (z. B. 16k Tokens) in begrenzte Chunks (z. B. 512–2048 Tokens) und packt sie gemeinsam mit aktiven Decode-Tokens in einen einzigen `StepSchedulePlan`. So blockiert ein einzelner riesiger Prompt niemals die Decode-TPOT aller anderen Nutzer.
- **Präemption (`PreemptionCoordinator`)**: Werden KV-Seiten knapp, werden niedrig priorisierte Sequenzen nach einer konfigurierbaren `PreemptionPolicy` verdrängt (Auslagern der Seiten in den Host-RAM oder Neuberechnung bei Wiederaufnahme), statt den gesamten Batch mit OOM abbrechen zu lassen.
- **Multi-Tenant-SLA-Governance (`AdmissionGovernanceController`)**: Erzwingt exakte **48-Byte-`TenantSlaPolicy`**-Budgets (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, Weighted-Fair-Queuing-`fair_share_weight` und `priority_tier`).

### 2.2 Paged-KV-Cache & MLA-Speicherersparnis-Rechnung (`core::kv` & `offload_kv`)

Statt pro Anfrage einen zusammenhängenden `[max_seq_len]`-KV-Puffer zu reservieren (was 60–80 % des VRAM durch interne/externe Fragmentierung verschwendet), unterteilt **`PagedKvPool`** das VRAM in physische Blöcke fester Größe, beschrieben durch **`KvBlockQuantDesc`** (48B, unterstützt `F32`, `BF16`, `F16`, `FP8` und quantisiertes KV). **`KvCacheManager`** bildet die logischen Positionen jeder Sequenz über eine `PagedKvBlockTable` auf physische `PagedBlockId`s ab — geschützt durch RAII-**`PageLeaseGuard`**s (verhindert Use-after-Free bei asynchronem Decode oder spekulativem Zurückspulen via 32B **`KvRewindReceipt`**).

#### Konkrete Speicherrechnung: Standard-GQA vs. Absorbed MLA Paged Attention

Betrachten wir ein 64-Schichten-Modell mit `hidden_size = 5120`, `head_dim = 128`, `BF16`-KV-Cache (2 Byte/Element) und einem **Kontext von 32.768 Tokens**:

| Attention-Architektur | Serving-Kernel (`synop-compute`) | KV-Bytes / Token / Schicht | Gesamtes KV-RAM (1 Seq @ 32k) | Gleichzeitige 32k-Seqs im 48-GB-KV-Pool |
| :--- | :--- | :--- | :---: | :---: |
| **Standard-MHA** (`40` KV-Heads) | `paged_attention_splitk` | `2 × 40 × 128 × 2B = 20,480 B` | **42,9 GB** | 1 Seq |
| **GQA-8** (`8` KV-Heads, z. B. Llama-3) | `paged_attention_splitk` | `2 × 8 × 128 × 2B = 4,096 B` | **8,59 GB** | 5 Seqs |
| **Absorbed MLA** (`d_c = 512`, `d_rope = 64`, DeepSeek V2/V3/V4) | `absorbed_mla_paged_attention` | `(512 + 64) × 2B = 1,152 B` | **2,42 GB** | **19 Seqs** (3,6× über GQA, 17,8× über MHA) |
| **Absorbed MLA + FP8-KV** (`1B` / Element) | `absorbed_mla_paged_attention` | `(512 + 64) × 1B = 576 B` | **1,21 GB** | **39 Seqs** |

Für ultralange Sparse-Kontexte (`MSA-2`) lädt **`OffloadedSparseKvPrefetcher`** kalte KV-Seiten (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) per Lookahead-Tickets (`LookaheadPrefetchTicket`) asynchron vor der Attention aus dem Host-RAM nach.

### 2.3 Prefix-Radix-Cache (`core::prefix_radix`)

Geteilte System-Prompts, Tool-Schemata, Few-Shot-Beispiele und Tree-of-Thought-Zweige machen häufig 70–95 % der Prompt-Tokens aus. **`PrefixRadixCache`** speichert fertige KV-Seiten in einem Radix-Trie, indiziert über ein **kollisionssicheres 4-Tupel `RadixEdgeKey`**:

1. **Token-ID-Chunk** (exakter seitenausgerichteter Token-Slice)
2. **`adapter_slot_id`** (verhindert, dass LoRA-Adapter A jemals zwischengespeicherte KV-Zustände in Adapter B leckt)
3. **32-Byte-`ModalityHash` (BLAKE2b-256)** (verhindert Kollisionen zweier unterschiedlicher Bilder/Audioclips, die identische `<image>`-Platzhalter-Tokens teilen!)
4. **KV-Präzisions- / Quantisierungs-Tag**

Unter Speicherdruck trägt **`PrefixRadixCache`** die **OOM-Verdrängungspriorität 8 (wird ZUERST verdrängt)** über **`RadixEvictionGuard`** — unreferenzierte zwischengespeicherte Präfixblöcke werden sofort freigegeben, bevor jemals eine aktive Anfrage verdrängt wird.

### 2.4 Multi-LoRA-Hot-Swapping & aushungerungsfreie Gewichtsumschaltung (`exec::spec_and_lora`)

**`MultiLoraBatchDispatcher`** bedient Dutzende kundenspezifischer Fine-Tunes innerhalb eines **einzigen Continuous Batch** mit **0 Byte Duplizierung des Basismodells**:
1. Pinnt einen unveränderlichen `Arc<AdapterOverlayBinding>`-Snapshot aus der Schicht-4-`AdapterBank`.
2. Gruppiert Batch-Tokens nach `adapter_slot_id` in exakte **48-Byte-GPU-POD-`SgmvSegmentEntry`**-Deskriptoren (`SgmvBatchDescriptor`).
3. Führt **1× gemeinsames eingefrorenes Basis-GEMM** (dichtes BF16/FP8 oder quantisiertes Q4/NVFP4) über den gesamten Batch aus und addiert anschließend das Niedrigrang-`LoRA`-/ `DoRA`-/`Steering`-Delta jedes Segments (`ΔW·x = (α/r) · B(A·x)`).

Wenn RL-Post-Training oder CI neue Basisgewichte veröffentlicht, tauscht **`WeightHotSwapCoordinator`** die aktive Generation atomar aus (`WeightSwapReceipt`, 48B mit eingebettetem 24B `HalEventToken`), ohne laufende Streams abzubrechen.

### 2.5 Spekulatives & Block-Diffusion-Decoding (`exec::spec_and_lora` & `speculative_bridge`)

Autoregressives Decoding ist speicherbandbreitenbegrenzt (zig GB an Gewichten werden gelesen, um 1 Token zu erzeugen). **`SpeculativeDecodeCoordinator`** (und **`FrontierSpeculativeBridge`**) verwandelt Decoding in einen rechenbegrenzten gebatchten Verifikationsschritt mit einem von **8 integrierten `SpecDraftStrategy`-Modi**:

- **`DSparkConfidence`** (`L3 DSparkConfidenceDrafter` + `HardwareAwareConfidenceScheduler`): Semi-AR-Low-Rank-Gated-RNN-Drafter, der die Entwurfslänge `K` dynamisch anhand von Hardware-Roofline und Token-Konfidenz anpasst.
- **`DFlashBlockDiffusion`** (`L3 DFlashBlockDiffusionDrafter`): 1-Pass nicht-kausaler Block-Diffusion-Drafter mit mehrschichtiger Ziel-KV-Injektion.
- **`MtpChain`** (`L3 MtpModuleChain`): Native DeepSeek-V3-/Raon-Multi-Token-Prediction-Heads direkt am Ziel-Trunk.
- **`TiDarSelfDraft`**: 1-Pass-Hybrid aus kausaler Verifikation und bidirektionalem Entwurf in einem einzigen Vorwärtspass.
- Klassisch **`DraftModel`**, **`MedusaHeads`**, **`EagleTree`** und **`PromptNgram`** (Lookup-Drafting für Code-/RAG-Bearbeitungen).

#### Exakte verlustfreie Rejection-Sampling-Garantie

Gegeben seien `K` Entwurfstokens `x_1, …, x_K` aus der Entwurfsverteilung `q(x)` sowie ein einzelner gebatchter Ziel-Vorwärtspass mit `p(x_1), …, p(x_{K+1})`:
- Ziehe für jede Position `i = 1..K` eine deterministische Gleichverteilung `u_i ~ Uniform(0, 1)` aus dem zustandslosen **`Philox4x32`** (`StatelessTokenSampler`) und akzeptiere `x_i` genau dann, wenn `u_i <= min(1, p(x_i) / q(x_i))`.
- Bei der ersten Ablehnung `j` ziehe ein Residual-Korrekturtoken aus `norm(max(0, p(x) - q(x)))` und **spule SOWOHL `KvCacheManager` (`KvRewindReceipt`) ALS AUCH `PagedStatePool` (SSM-/SNN-CoW-Snapshot-Rollback) atomar auf Position `j` zurück**.
- **Mathematisches Theorem**: Der entstehende Tokenstrom ist **beweisbar verteilungsidentisch** zum direkten Sampling aus dem Zielmodell allein — null Qualitätsverlust bei 2–4× höherem Decode-Durchsatz.

#### Wahl der passenden spekulativen Strategie (`SpecDraftStrategy`)

| Strategie | Extra-Params / Speicher | Separater Draft-Checkpoint nötig? | Beste Arbeitslast & Batch-Regime |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Winziger Gated-RNN-Drafter | Ja (leichter Drafter) | Allgemeiner interaktiver LLM-Chat (`Batch 1–16`); `HardwareAwareConfidenceScheduler` passt `K` automatisch pro Token an. |
| **`DFlashBlockDiffusion`** | Leichter nicht-kausaler Block-Head | Ja (Block-Diffusion-Drafter) | Reasoning / lange CoT-Generierung, bei der 8–16 parallele Draft-Tokens schwere Zielgewichte amortisieren. |
| **`MtpChain`** | Native MTP-Projektionsköpfe | Nein (in DeepSeek-V3 / Raon enthalten) | Sofortige native Beschleunigung ohne Zusatzsetup, wann immer der Basis-Checkpoint bereits `MtpDepthHead`-Gewichte enthält. |
| **`TiDarSelfDraft`** | 0 Extra-Params | Nein (Self-Drafting in 1 Pass) | Hybride AR-/Diffusionsmodelle (`TiDARRecipe`), die frühere Tokens verifizieren und gleichzeitig den nächsten Block entwerfen. |
| **`DraftModel`** | Kleines Begleitmodell (z. B. 1B für 70B) | Ja (gleicher Tokenizer erforderlich) | Klassisches spekulatives Decoding, wenn ein kleines Geschwistermodell derselben Familie existiert. |
| **`EagleTree` / `MedusaHeads`** | Feature-Baum / Multi-Heads | Ja (trainierte Heads) | Hohe Akzeptanz bei Niedrigtemperatur-Code-/Matheaufgaben durch baumstrukturierte Verifikation (`SpecTreeCandidate`). |
| **`PromptNgram`** | 0 Extra-Params | Nein | Code-Bearbeitung, RAG-Zusammenfassungen und Dokument-Rewriting, bei dem Ausgabetokens direkt aus dem Prompt kopiert werden. |

### 2.6 Decoding-Steuerung & lock-freie Beobachtbarkeit (`core::decode`, `exec::telemetry`)

- **Deterministisches Sampling & Grammatik-Constraints**: `StatelessTokenSampler` (`Philox4x32` garantiert batch-invariante Ausgaben unabhängig von der Batch-Größe), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, `TypicalLogitsWarper`, `EpsilonLogitsWarper`, `EtaLogitsWarper`), **32× `BitPackedWord` `GrammarBitmaskFsm`** für Zero-Overhead-JSON-/Regex-geführtes Decoding, `StopCriteriaEvaluator` und streamender UTF-8-`ByteVocabDetokenizer`.
- **Zero-Lock-Telemetrie**: `LiveTelemetrySidecar` sammelt 256-Bucket-**`LockFreeHdrHistogram`**-Latenzquantile (p50/p95/p99 TTFT & TPOT) über einen Vyukov-MPSC-**`BoundedTelemetryRing`** (32B `KvLayerTelemetryRec`) und stellt **`ServingSloSnapshot`** für Autoscaler und `synop-inspect` bereit.

### 2.7 Schritt-für-Schritt-Trace: Eine vollständige Engine-Iteration

Um zu sehen, wie alle Schicht-5-Subsysteme ohne Locks oder Stalls ineinandergreifen, verfolgen wir einen einzelnen Millisekunden-Schritt innerhalb der `ServingEngine`:

1. **Zulassung & SLA-Prüfung**: Eingehende Anfragen gelangen in die `EngineCoreQueue` und durchlaufen `AdmissionGovernanceController::admit`, das mandantenspezifische `TenantSlaPolicy`-WFQ-Gewichte, In-Flight-Obergrenzen und KV-Seitenlimits (`FLAG_REJECT_ON_SLO_BREACH` oder `FLAG_ALLOW_PREEMPT`) durchsetzt.
2. **Prefix-Radix-Lookup**: Für jede neu zugelassene Anfrage durchsucht `PrefixRadixCache::match_prefix` den 4-Tupel-Radix-Baum `(tokens, adapter_slot_id, mm_hash, kv_precision)` und hängt bestehende physische `PagedBlockId`s direkt an die `PagedKvBlockTable` der Sequenz — 100 % der Prefill-Rechenarbeit für getroffene Seiten entfallen.
3. **Iterationsplanung**: `ContinuousBatchScheduler::plan_next_step` packt mittels `TokenBudgetPlanner` `(aktive Decode-Tokens) + (gechunkte Prefill-Slices)` in einen `StepSchedulePlan`. Kann `PagedKvPool` neue Seiten-Leases nicht bedienen, räumt `RadixEvictionGuard` zuerst ungenutzte Priorität-8-Präfixseiten frei; erst wenn freie Blöcke danach noch immer nicht ausreichen, verdrängt `PreemptionCoordinator` die am niedrigsten priorisierte laufende Sequenz.
4. **Gebatchte Ausführung + Multi-LoRA-SGMV**: Die Ausführungs-Engine startet **1× eingefrorenen Basismodell-Pass** (CUDA-Graph-gebucketed über `DecodeGraphBucketRunner` für Decode-Batches oder `flash_attn_varlen` für Ragged-Prefill), während `MultiLoraBatchDispatcher` anfragespezifische `SgmvSegmentEntry`-Adapter-Deltas im Flug überlagert.
5. **Spekulative Verifikation & atomares Rollback**: Bei aktiver Spekulation verifiziert `SpeculativeDecodeCoordinator` `K` Entwurfstokens in einem Vorwärtspass, führt zustandsloses `Philox4x32`-Rejection-Sampling aus und spult sowohl `KvCacheManager` (`KvRewindReceipt`) als auch `PagedStatePool` (für hybride SSM-/SNN-Modelle) atomar zurück, falls Token `j < K` abgelehnt wird.
6. **Grammatikfilter, Detokenisierung & Streaming**: `GrammarBitmaskFsm` maskiert ungültige Tokens, bevor `StatelessTokenSampler` das nächste Token auswählt; `StopCriteriaEvaluator` prüft EOS-/Stoppsequenzen; `ByteVocabDetokenizer` gibt gültiges UTF-8 inkrementell in einen 32-Byte-`TokenStreamFrame` auf `ServingTransportPort` aus; und `LiveTelemetrySidecar` protokolliert die Schrittlatenz, ohne den Hot Path zu blockieren.

---

## 3. Alle 6 Serving-Paradigmen (`exec::pipeline` & `exec::disagg`)

`PipelineRegistry` stellt einen einheitlichen `ServingPipeline`-Trait (`0 E0191`) über sechs produktive Deployment-Paradigmen hinweg bereit:

| # | Serving-Paradigma | Integrierte Pipeline / Primitive | Konkretes Deployment-Rezept |
| :-: | :--- | :--- | :--- |
| **1** | **Autoregressives Token-Streaming** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLMs & VLMs; Chunked Prefill (`TokenBudgetPlanner`), FP8-/BF16-Paged-KV, Prefix-Caching für System-Prompts und `MtpChain`/`DSparkConfidence`-Drafting aktivieren. |
| **2** | **Iteratives Denoising / Flow & diskrete Diffusion** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | Bild-/Video-DiT, Flux, SD3 Rectified Flow, DMD2/sCM 1–4-Schritt-Generatoren; `Philox4x32`-Seeds pro Anfrage fixieren für reproduzierbare Ergebnisse über gebatchte CFG-Schritte. |
| **3** | **Audio / Sprache, World-Rollout & Echtzeitsteuerung** | `AutoregressivePipeline` (Encoder-Decoder/Codec-LM), `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + NaN-Not-Aus) | Whisper/Conformer-RNNT-Streaming-ASR, Cosmos/Genie-Latent-Rollouts oder 10–500-Hz-Robotik-VLA-Regelschleifen mit harten Mikrosekunden-Deadline-SLAs, überwacht durch `LockFreeHdrHistogram`. |
| **4** | **Embedding- & Reranking-Batches** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + L2-Normalisierung) | Hochdurchsatz-BERT-, XLM-R-, BGE- und E5-bidirektionale Encoder; KV-Allokation deaktivieren (`total_blocks = 0`) und `flash_attn_varlen`-Ragged-Packing maximieren. |
| **5** | **Disaggregiertes Prefill / Decode** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `KvTransferBackend`, `CoalescedPageRun` (32B), `handle_peer_abort` | Dedizierter **Prefill-Pool** (rechenbegrenzt, hohe TFLOPS) streamt koaleszierte KV-Seitenläufe schichtweise an einen **Decode-Pool** (bandbreitenbegrenzt, große HBM-Kapazität); Peer-Abbrüche geben Leases sauber ohne Kaskadenfehler frei. |
| **6** | **Edge / Mobile / Game Single-Binary** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (32B `TokenStreamFrame`) | Abhängigkeitsfreies Einzel-Binary auf CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM und Unreal Engine 5 (`-fno-exceptions -fno-rtti`). |

#### Vertiefung: Disaggregiertes Prefill/Decode & harte Echtzeitsicherheit

- **Disaggregiertes Serving (`exec::disagg`)**: Lange Prompts sind rechenbegrenzt, während Decode HBM-bandbreitenbegrenzt ist. Die Aufteilung auf separate Prefill- (`DisaggRole::Prefill`) und Decode- (`DisaggRole::Decode`) Pools verhindert, dass TTFT-Spitzen die TPOT beeinträchtigen. `DisaggregatedKvTransferPort` fasst zusammenhängende Seitenindizes zu 32-Byte-**`CoalescedPageRun`**-Deskriptoren zusammen, prüft Remote-Slab-Grants (`VerifiedRemoteSlabGrant`) und streamt KV-Schichten asynchron über `KvTransferBackend` (RDMA/NVLink/IPC/InProcess). Stürzt ein Peer mitten in der Übertragung ab, liefert `handle_peer_abort` einen `PeerAbortReport` und gibt sämtliche geleasten Blöcke deterministisch frei.
- **Harte Echtzeit-VLA- & Robotiksteuerung (`RealtimeControlPipeline`)**: In physischen 10–500-Hz-Regelschleifen sind stille `NaN`-Ausgaben oder ungeclippte Drehmoment-Deltas physisch gefährlich. `RealtimeControlPipeline` erzwingt Mikrosekunden-Deadline-SLAs, klemmt jeden vorhergesagten Action-Chunk durch **`ActionSafetyBounds`** (`lower`, `upper` und schrittweises `max_abs_delta`) und löst bei jedem nicht-endlichen Tensor deterministisch einen Nullgeschwindigkeits-Not-Aus aus.
- **Strukturierte Ausgabe mit Grammatik-Constraints (`GrammarBitmaskFsm`)**: Aufgebaut aus 32× Schicht-0-`BitPackedWord`-Bitsets wendet `GrammarBitmaskFsm` exakte JSON-Schema- oder Tool-Call-Grammatikmasken in Mikrosekunden direkt auf Logits an — ganz ohne Python-Regex-Backtracking oder zusätzliche Host-Device-Synchronisationen.

---

## 4. Vollständige End-to-End-Beispiele

### 4.1 Python: Paged KV + 4-Tupel-Prefix-Radix-Cache + Continuous Batching + Sampling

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

### 4.2 Rust: `ServingEngine` mit Multi-LoRA & spekulativer Verifikation komponieren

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

## 5. Checkliste zur Produktionskonfiguration & Optimierung

| Parameter | Empfohlener Startwert | Optimierungs-Abwägung |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (decode-lastig) oder `32` (Long-Context-Prefill) | Kleinere Seiten minimieren Tail-Verschnitt & verfeinern die Prefix-Cache-Treffergranularität; größere Seiten verbessern das Speicher-Coalescing in `paged_attention_splitk`. |
| **KV-Präzision (`KvBlockQuantDesc`)** | `BF16`-Baseline → `FP8` (`E4M3FN`) ab ≥32k Kontext | Halbiert KV-VRAM & verdoppelt die maximalen parallelen Sequenzen; Perplexität vor Aktivierung anhand von Needle-in-a-Haystack-Evals prüfen. |
| **Chunked-Prefill-Budget (`TokenBudgetPlanner`)** | `1024–2048` Tokens/Schritt (interaktiv) / `4096+` (Offline-Batch) | Kleinere Budgets straffen p99-Decode-TPOT bei eingehenden langen Prompts; größere Budgets erhöhen die Prefill-TFLOPS-Auslastung. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50 %` der `PagedKvPool`-Blöcke | Kann großzügig dimensioniert werden, da Priorität-8-Verdrängung ungenutzte Präfixblöcke vor jeder Präemption automatisch zurückgewinnt. |
| **Spekulativer Lookahead (`max_draft_tokens`)** | `4–6` (`MtpChain` / `DSparkConfidence`) oder `8–16` (`DFlashBlockDiffusion`) | Erhöhen bei kleinen Batches (1–8, bandbreitenbegrenzt); senken oder über `HardwareAwareConfidenceScheduler` automatisch drosseln bei großen Batches (32+). |
| **CUDA-Graph-Buckets (`DecodeGraphBucketRunner`)** | Zweierpotenzen (`1, 2, 4, 8, 16, 32, 64`) | Eliminiert CPU-Launch-Overhead beim Small-Batch-Decode und hält gleichzeitig den VA-Bedarf des privaten Pools begrenzt. |

#### Schritt-für-Schritt-Formel zur Dimensionierung der KV-Pool-Kapazität

Dimensionieren Sie `PagedKvPool::new(qdesc, total_blocks)` vor dem Produktivbetrieb anhand Ihres Hardware-Speicherbudgets statt per Schätzung:

1. **Verfügbares KV-VRAM berechnen**:
   ```text
   KV_Budget_Bytes = Total_GPU_VRAM - Model_Weight_Bytes - LoRA_Bank_Bytes - Activation_And_Graph_Headroom (typically 2–4 GB)
   ```
2. **Exakte Bytes pro KV-Seite berechnen** (`qdesc.block_bytes` für Standard-GQA bzw. komprimierte latente Seitengröße für MLA):
   ```text
   Block_Bytes_GQA = 2 (K & V) * num_layers * page_size_tokens * num_kv_heads * head_dim * dtype_bytes
   Block_Bytes_MLA = num_layers * page_size_tokens * (d_c + d_rope) * dtype_bytes
   ```
3. **`total_blocks` & maximale gleichzeitige Token-Kapazität ableiten**:
   ```text
   total_blocks       = floor(KV_Budget_Bytes / Block_Bytes)
   max_kv_tokens_pool = total_blocks * page_size_tokens
   ```
4. **Leitplanken setzen**: Konfigurieren Sie `PrefixRadixCache` `max_cached_pages` auf `25–50 %` von `total_blocks`, legen Sie mandantenspezifische `max_kv_pages` in `TenantSlaPolicy` fest und überwachen Sie `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics` unter synthetischer Spitzenlast, bevor Sie Produktionsverkehr freischalten.

*Beispiel (RTX 6000 Ada 48 GB für ein 8B-BF16-GQA-8-Modell, 32 Schichten, `head_dim = 128`, `page_size_tokens = 16`, `BF16`-KV)*:
- Gewichte (`16 GB`) + Reserve (`4 GB`) lassen `28 GB` für den KV-Cache.
- `Block_Bytes_GQA = 2 * 32 * 16 * 8 * 128 * 2B = 2,097,152 B` (exakt **2 MiB / Seite**).
- `total_blocks = 28 GiB / 2 MiB = 14,336 Seiten` → **`229,376` gleichzeitige KV-Tokens** (z. B. 56 simultane 4k-Kontext-Nutzer oder >110 Nutzer mit FP8-KV).

---

## 6. Playbook zur Fehlerbehebung im Serving-Betrieb

| Symptom | Wahrscheinliche Ursache | Konkrete Lösung in `synop-serve` |
| :--- | :--- | :--- |
| **KV-Pool-OOM / plötzliche Präemptionsspitzen** | `PagedKvPool` zu klein für stoßhafte `max_new_tokens` oder geleakte `PageLeaseGuard`s bei abgebrochenen Streams. | KV-Blöcke auf `FP8` umstellen (oder MLA `absorbed_mla_paged_attention` nutzen), `max_kv_pages` pro Mandant in `TenantSlaPolicy` begrenzen und prüfen, ob `KvCacheManager::used_pages` nach Stream-Abbruch wieder auf 0 fällt. |
| **Prefill-Tail-Latenz (p99-TTFT-Spitzen)** | Ungechunkte Prompts mit mehreren tausend Tokens blockieren Decode-Iterationen, oder Cache-Misses bei geteilten System-Prompts. | Chunked Prefill via `TokenBudgetPlanner` (`1024–2048` Token-Budget) aktivieren und `PrefixRadixCache`-Trefferrate (`PrefixCacheMetrics`) prüfen; sicherstellen, dass System-Prompts sauber auf `page_size_tokens`-Grenzen ausgerichtet sind. |
| **LoRA-Rang- / Adapter-Slot-Mismatch** | Angefragte `adapter_slot_id` nicht in der `AdapterBank` registriert, oder LoRA-Rang `r` überschreitet den konfigurierten Segmentpuffer des Dispatchers. | Aktive Slots im `MultiLoraBatchDispatcher` prüfen, verifizieren dass `AdapterId::as_overlay_tag()` zu den geladenen `AdapterLayerWeights` passt und `max_active_adapters_per_batch` die gleichzeitige Mandantenzahl abdeckt. |
| **Niedrige spekulative Akzeptanzrate (< 40 %)** | Domänenverschiebung zwischen Draft- & Zielmodell, hohe Sampling-Temperatur (`T > 1.0`) oder Sättigung bei großen Batches, bei denen Verifikationskosten > Ersparnis sind. | `HardwareAwareConfidenceScheduler` (`DSparkConfidence`) aktivieren, um Entwurfslänge `K` bei geringer Konfidenz automatisch zu kürzen, auf On-Distribution-`MtpChain`/`DFlashBlockDiffusion` wechseln oder Spekulation oberhalb von Batchgröße 32 deaktivieren. |
| **Prefix-Cache-Thrashing (0 % Trefferrate)** | Dynamische Zeitstempel/UUIDs an Token 0 des System-Prompts oder abweichender `ModalityHash` / `adapter_slot_id` im `RadixEdgeKey`. | Dynamische Metadaten pro Anfrage ans **Ende** des Prompts verschieben, damit statische Instruktionen präfixausgerichtet bleiben, und verifizieren, dass `modality_hash`-Eingaben für identische Bilder deterministisch sind. |
| **Hängenbleiben disaggregierter Pools nach Worker-Absturz** | Verwaistes Remote-KV-Transfer-Lease bleibt offen, wenn ein Prefill- oder Decode-Peer mitten im Transfer abbricht. | Sicherstellen, dass Transport-Health-Monitore `DisaggregatedKvTransferPort::handle_peer_abort` aufrufen, um `PeerAbortReport` auszuwerten und verwaiste `InFlightKvTransfer`-Seiten sofort freizugeben. |

---

## 7. Schnelle Verifikations-Checkliste (Schichten 4–5)

Führen Sie diese CPU-isolierten Tests aus, um alle 31 Modellrezepte, Tokenizer, CoW-Zustands-Forks, Paged-KV-Pools, Prefix-Radix-Bäume, Multi-LoRA-Dispatch, spekulative Verifikation und Serving-Governance zu prüfen:

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```

---

Für C99/C++20-, C#/.NET/Unity-, TypeScript-, Java/Kotlin- sowie Android/iOS-Serving-Bindings siehe [08 — Polyglot-Interop & Game-/Mobile-Engines](08-polyglot-interop-and-engines.md). Für RL-Post-Training-Pipelines, die aktualisierte Gewichte per Hot-Swap in die `ServingEngine` einspielen, siehe [05 — Universelles RL & Post-Training](05-universal-rl-and-post-training.md).
