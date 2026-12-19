# 04 — Modèles et service à haut débit (`synop-model` et `synop-serve`)

Les couches 4 et 5 assemblent les briques neuronales de la couche 3 en **31+ architectures de modèles de production** (`synop-model`) et les exécutent au sein d'un moteur de service en Rust pur sans dépendance externe (`synop-serve`) couvrant **6 paradigmes d'inférence**. Les deux crates imposent une séparation architecturale stricte (`INV-5`) : **zéro boucle d'entraînement, zéro optimiseur et zéro branchement matériel codé en dur**, afin qu'exactement le même code de service s'exécute à l'identique sur CPU, GPU NVIDIA, Apple Metal UMA, Vulkan et accélérateurs Out-of-Tree (OOT).

---

## 1. Couche 4 — Organisation des modèles et état d'exécution (`synop-model`)

### 1.1 Séparation stricte en 3 axes : Topologie vs Poids vs État d'exécution CoW

Les bases de code ML classiques collent la structure du graphe, les tenseurs de poids, les caches KV et les correctifs LoRA dans un unique objet `nn.Module` mutable — ce qui rend la recherche par faisceau, les adaptateurs multi-locataires et le rechargement de poids sans interruption sujets aux erreurs. `synop-model` découpe chaque modèle en **six sous-systèmes orthogonaux** (tous en `#![forbid(unsafe_code)]`) :

| Sous-système | Types cœur | Responsabilité |
| :--- | :--- | :--- |
| **1. Topologie figée** (`topology`) | `NetRegistry`, `ModelConfig` (64B), `ModelInstance`, `PathRegistry`, `ModelGraphBuilder` | DAG multi-sous-réseaux immuable (par ex., `VisionEncoder → Projector → CausalDecoder`) avec chemins canoniques `ParamPathId` et liaisons `PortEdgeBinding`. |
| **2. Poids zéro-copie** (`weights`) | `WeightBank`, `ShardedWeightManifest`, `SafetensorsWeightSource`, `GgufWeightSource`, `AliasGroupVerifier` | Liaisons de poids mappées en mémoire avec protection anti-ZIP-slip sur les partitions, vérification des poids liés et vues `WeightBufferView` zéro-copie. |
| **3. État d'exécution CoW** (`state`) | `ModelStateContainer`, `StateBank`, `StateEpochStamp` (32B), `StateBranchId` | Conteneur d'état purement fonctionnel Copy-on-Write (`Arc`) avec **`fork_branch` en O(1)** sur 4 emplacements cœur (`KvCache`, `SsmRecurrent`, `Spiking`, `CalibrationAndStats`) ainsi que des emplacements de trajectoire (`DenoisingTrajectorySlot`, `WorldLatentSlot`, `ControlWindowSlot`, `DiscreteDiffusionStateSlot`). |
| **4. SSOT de précision** (`precision`) | `PrecisionMapManager`, `PathPrecisionEntry` (64B), 14 `QuantRecipePreset`, `KvCachePrecisionSpec` | Règles de précision mixte et quantification par motif glob (`PathGlobMatcher`), `QatStePolicy` et imposition des coordonnées FP32 `GATE-07`. |
| **5. Adaptateurs sans verrou** (`adapter`) | `AdapterBank`, `AdapterId`, `AdapterOverlayBinding`, `ParamTransform` | Surcouches `LoRA`, `DoRA`, `QLoRA` et `Steering` échangeables à chaud + transformations orthogonales `WeightNorm`/`SpectralNorm`/`SemiStructured2To4` avec **0 octet de duplication des poids de base**. |
| **6. Modalité et intégrité** (`modality`, `blake2b`) | `ModalityRouter`, `ModalityHash` (32B RFC 7693 `Blake2b256`), `ModalitySpanHeader` (48B), `ActionSafetyBounds` | Hachage adressé par contenu pour le cache préfixe multimodal et écrêtage sûr matériellement (imposition FP32 `GATE-07` pour nuages de points 3D, voxels et tronçons d'actions robotiques). |

> **Pourquoi le `fork_branch` CoW en O(1) est déterminant** : Lors d'une recherche Tree-of-Thought, de rollouts Monte-Carlo ou d'une recherche par faisceau, cloner un cache KV ou un état récurrent SSM de 4 Go saturerait la bande passante mémoire. `StateBank::fork_branch` incrémente un compteur de références `Arc` en quelques nanosecondes ; les pages physiques ne sont copiées que lorsqu'une branche enfant diverge et écrit un nouveau token.

#### Comment précision, intégrité et adaptateurs se composent sans copier les poids

1. **`PrecisionMapManager` et 14 `QuantRecipePreset`** : Au lieu de disperser des appels `.to(bf16)` dans le code du modèle, la couche 4 lie chaque `ParamPathId` à une **`PathPrecisionEntry`** de 64 octets (dtype avant, dtype d'accumulation, format de stockage des poids et dtype du cache KV). `PathGlobMatcher` vous permet d'écrire des règles déclaratives (par ex., `"*.layers.*.mlp.*"` → `Nvfp4E2M1`, `"*.lm_head"` → `BF16`, tandis que `GATE-07` épingle inconditionnellement les coordonnées 3D et tronçons d'actions robotiques en `F32`).
2. **Intégrité RFC 7693 `Blake2b256` et `ModalityHash`** : Les partitions de poids comme les charges multimodales (images, trames audio, nuages de points 3D) reçoivent une empreinte de 32 octets via `Blake2b256` en Rust pur. Tout basculement silencieux de bit dans un checkpoint ou toute image discordante produit un hachage distinct avant même le lancement d'un seul noyau.
3. **`AdapterBank` zéro-copie et `ScopedAdapterOverlay`** : Les adaptateurs fine-tunés `LoRA`, `DoRA`, `QLoRA` et `Steering` vivent dans une banque d'instantanés sans verrou indexée par `AdapterId`. Attacher un adaptateur à une passe avant crée un `ScopedAdapterOverlay` (`INV-5` : **0 octet de copie des poids de base**), et les `ParamTransform` orthogonales (`WeightNorm`, `SpectralNorm`, `SemiStructured2To4`, `ScaleShift`) se composent proprement par-dessus.

### 1.2 Les 31+ recettes de modèles intégrées (`ArchitectureRegistry::with_builtins()`)

`ArchitectureRegistry::with_builtins()` livre **31 implémentations concrètes de `ModelArchitectureRecipe`** couvrant 35+ `model_type` HuggingFace via un parseur JSON RFC 8259 sans crate externe (`HfConfig::from_json_str`) :

| Modalité / Paradigme | Structures de recettes intégrées (`synop_model::recipe`) | Familles de modèles prises en charge (`model_type`) |
| :--- | :--- | :--- |
| **LLM autorégressifs et de pointe** | `CausalGqaDecoderRecipe`, `DeepSeekMlaRecipe`, `DeepSeekV4Recipe`, `Qwen4FrontierRecipe`, `KimiK3Recipe`, `RaonHelmertMhcRecipe`, `NemotronLatentMoeRecipe`, `MiniMaxM4Msa2Recipe`, `LoopedTransformerRecipe`, `MultilingualEncoderRecipe`, `MultilingualEncDecRecipe` | Llama 1/2/3/4, Qwen 2/2.5/3/4, Mistral, Mixtral, Gemma 1/2/3, GPT-2/NeoX, Phi, DeepSeek V2/V3/V4 (MLA + MoE), KRAFTON Raon (mHC Helmert), Kimi-K3, Nemotron Latent MoE, MiniMax MSA-2, BERT/XLM-R/BGE/T5 |
| **Séquences linéaires, SSM et hybrides** | `HybridSsmRecipe`, `LinearAttentionHybridRecipe`, `TttTitansRecipe`, `HNetRecipe` | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet / KDA, Transformer-SSM hybride, TTT-Linear / Titans, découpage dynamique H-Net |
| **Vision et multimodal** | `ConvNeXtVisionRecipe`, `MultimodalVlmRecipe` | ConvNeXt, ViT, DINOv2, SigLIP, CLIP, Vision-Langage (`VLM` avec `EncoderProjectorBridge`), Deformable DETR |
| **Diffusion, flux et DLM discret** | `DiffusionFlowDiTRecipe`, `LLaDARecipe`, `TiDARRecipe`, `DiffusionGemmaRecipe` | DiT, Flux, SD3 / Rectified Flow, Wan Video DiT, LLaDA, TiDAR (hybride AR/diffusion 1 passe), Diffusion-Gemma |
| **Audio et parole** | `ConformerAudioRecipe`, `RnntConformerAsrRecipe` | Whisper, Conformer-ASR, transducteurs streaming RNN-T, Codec-LM audio multi-dictionnaires (RVQ/FSQ) |
| **Modèles du monde et IA physique / Robotique** | `WorldModelRecipe`, `PhysicalVlaRecipe` | Modèles du monde Cosmos / Genie / DIAMOND / V-JEPA2-AC, politiques robotiques VLA avec `ActionSafetyBounds` |
| **3D, scientifique et neuromorphique** | `GaussianSplatting3dRecipe`, `InstantNgpNerfRecipe`, `Fno2dPdeRecipe`, `GraphTransformerGpsRecipe`, `SpikformerRecipe`, `AelifNeuromorphicRecipe` | 3DGS, NeRF HashGrid Instant-NGP, solveurs EDP FNO-2D, Transformers de graphes équivariants GPS, Spikformer, SNN AELIF |

### 1.3 Étape par étape : chargement de checkpoints et tokéniseurs Rust natifs

Chaque chargement de checkpoint suit un **pipeline de vérification en 4 étapes sans pickle** :

1. **Analyser `config.json` et construire la topologie figée** : Appelez `HfConfig::from_json_str` et `ArchitectureRegistry::with_builtins().build_from_config(&cfg, seed)` pour produire une `BuiltArchitecture` munie de `ParamPathId` canoniques et d'un `WeightKeyMapper` qui fait correspondre les noms de tenseurs HuggingFace/GGUF aux chemins SynOP.
2. **Mapper les poids en mémoire en toute sécurité** :
   - **Safetensors v1** : Ouvrez des fichiers `.safetensors` uniques ou partitionnés via `ShardedWeightManifest` + `SafetensorsWeightSource`. Chaque nom de fichier de partition passe par `synop_hal::PathNormalizer` (bloquant toute traversée ZIP-slip `../`), et chaque tranche tensorielle est vérifiée aux bornes et éventuellement vérifiée finie.
   - **GGUF v3** : Ouvrez des fichiers `.gguf` quantifiés via `GgufWeightSource` (`Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ2_XXS`, `BF16`, `F16`, `F32`). Les blocs restent empaquetés en place dans `WeightBank` — aucune expansion préalable en float32.
3. **Vérifier l'intégrité et attacher d'éventuels adaptateurs** : Calculez une empreinte RFC 7693 `Blake2b256` de 32 octets sur les en-têtes/tenseurs du checkpoint, vérifiez les poids liés via `AliasGroupVerifier` et enregistrez les adaptateurs LoRA/DoRA dans `AdapterBank` sans toucher aux tampons de poids de base.
4. **Charger un tokéniseur natif sans crate externe** : `TokenizerLoader` / `TokenizerRegistry` analyse nativement `tokenizer.json` de HuggingFace pour les trois grands algorithmes :
   - **`ByteLevelBpeTokenizer`** (GPT-2/Llama-3/Qwen/DeepSeek, utilisant `gpt2_byte_to_unicode`)
   - **`WordPieceTokenizer`** (BERT/BGE/E5, préfixes de continuation `##`)
   - **`UnigramTokenizer`** (segmentation de Viterbi SentencePiece / T5 / Gemma / XLM-R)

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

## 2. Couche 5 — Moteur de service de production (`synop-serve`)

`synop-serve` orchestre les requêtes entrantes à travers un pipeline déterministe sans verrou conçu pour maximiser l'utilisation GPU/CPU tout en respectant des SLO stricts de latence TTFT (Time-To-First-Token) et TPOT (Time-Per-Output-Token).

```mermaid
flowchart LR
    REQ["Requêtes entrantes<br/>(Texte / Image / Vidéo / Audio)"] --> SCH["Ordonnanceur de<br/>batching continu"]
    SCH --> RAD["Cache Radix de préfixes<br/>(KV de prompt partagé)"]
    SCH --> PKV["Allocateur de blocs KV paginés<br/>(Zéro fragmentation)"]
    SCH --> LORA["Routeur Multi-LoRA<br/>(Adaptateurs par requête)"]
    RAD & PKV & LORA --> EXEC["Moteur d'exécution<br/>(Prefill / Decode / Désagrégé)"]
    EXEC --> SPEC["Vérificateur spéculatif<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Flux de sortie + Télémétrie"]
```

### 2.1 Ordonnanceur de batching continu (`core::sched` et `exec::gov_and_transport`)

Le batching statique force les requêtes rapides à attendre la séquence la plus longue du lot, gaspillant 50 à 80 % des FLOPs de l'accélérateur. `ContinuousBatchScheduler` ordonnance à la **granularité de l'itération (pas de token)** :

- **Pré-remplissage découpé via `TokenBudgetPlanner` 48B** : Découpe les longs prompts (par ex., 16k tokens) en tronçons bornés (par ex., 512–2048 tokens) et les regroupe avec les tokens de décodage actifs dans un seul `StepSchedulePlan`. Cela empêche un unique prompt massif de bloquer la TPOT de décodage pour tous les autres utilisateurs.
- **Préemption (`PreemptionCoordinator`)** : Lorsque les pages KV viennent à manquer, les séquences de faible priorité sont préemptées selon une `PreemptionPolicy` configurable (échange des pages vers la RAM hôte ou recalcul à la reprise) plutôt que de faire planter le lot par OOM.
- **Gouvernance SLA multi-locataires (`AdmissionGovernanceController`)** : Applique des budgets exacts **`TenantSlaPolicy` de 48 octets** (`ttft_slo_us`, `tpot_slo_us`, `max_in_flight_reqs`, `max_tokens_per_sec`, `max_kv_pages`, file équitable pondérée WFQ `fair_share_weight` et `priority_tier`).

### 2.2 Cache KV paginé et calcul d'économie mémoire MLA (`core::kv` et `offload_kv`)

Au lieu de réserver un tampon KV contigu `[max_seq_len]` par requête (ce qui gaspille 60 à 80 % de VRAM en fragmentation interne/externe), **`PagedKvPool`** découpe la VRAM en blocs physiques de taille fixe décrits par **`KvBlockQuantDesc`** (48B, prenant en charge `F32`, `BF16`, `F16`, `FP8` et KV quantifié). **`KvCacheManager`** associe les positions logiques de chaque séquence aux `PagedBlockId` physiques via une `PagedKvBlockTable` protégée par des **`PageLeaseGuard`** RAII (empêchant tout use-after-free pendant le décodage asynchrone ou le retour arrière spéculatif via **`KvRewindReceipt`** 32B).

#### Calcul mémoire concret : GQA standard vs Attention paginée MLA absorbée

Considérons un modèle de 64 couches avec `hidden_size = 5120`, `head_dim = 128`, cache KV `BF16` (2 octets/élément) et un **contexte de 32,768 tokens** :

| Architecture d'attention | Noyau de service (`synop-compute`) | Octets KV / Token / Couche | RAM KV totale (1 séq @ 32k) | Séq 32k concurrentes dans un pool KV de 48 Go |
| :--- | :--- | :--- | :---: | :---: |
| **MHA standard** (`40` têtes KV) | `paged_attention_splitk` | `2 × 40 × 128 × 2B = 20,480 B` | **42.9 GB** | 1 séq |
| **GQA-8** (`8` têtes KV, ex. Llama-3) | `paged_attention_splitk` | `2 × 8 × 128 × 2B = 4,096 B` | **8.59 GB** | 5 séq |
| **MLA absorbée** (`d_c = 512`, `d_rope = 64`, DeepSeek V2/V3/V4) | `absorbed_mla_paged_attention` | `(512 + 64) × 2B = 1,152 B` | **2.42 GB** | **19 séq** (3.6× par rapport à GQA, 17.8× par rapport à MHA) |
| **MLA absorbée + KV FP8** (`1B` / élem) | `absorbed_mla_paged_attention` | `(512 + 64) × 1B = 576 B` | **1.21 GB** | **39 séq** |

Pour les contextes creux ultra-longs (`MSA-2`), **`OffloadedSparseKvPrefetcher`** prépare de manière asynchrone les pages KV froides (`MSA2_OFFLOAD_BLOCK_TOKENS` / `MSA2_OFFLOAD_PAGE_BYTES`) depuis la RAM hôte avant l'attention grâce à des tickets d'anticipation (`LookaheadPrefetchTicket`).

### 2.3 Cache Radix de préfixes (`core::prefix_radix`)

Les prompts système partagés, schémas d'outils, exemples few-shot et branches Tree-of-Thought représentent souvent 70 à 95 % des tokens d'un prompt. **`PrefixRadixCache`** stocke les pages KV calculées dans un arbre radix indexé par un **quadruplet `RadixEdgeKey` résistant aux collisions** :

1. **Tronçon d'IDs de tokens** (tranche exacte alignée sur la taille de page)
2. **`adapter_slot_id`** (empêche un adaptateur LoRA A de fuiter des états KV en cache vers un adaptateur B)
3. **`ModalityHash` de 32 octets (BLAKE2b-256)** (empêche deux images ou extraits audio différents partageant les mêmes tokens de remplacement `<image>` d'entrer en collision !)
4. **Étiquette de précision / quantification KV**

Sous pression mémoire, **`PrefixRadixCache`** porte la **priorité d'éviction OOM 8 (évincé EN PREMIER)** via **`RadixEvictionGuard`** — les blocs de préfixes en cache non référencés sont récupérés immédiatement avant qu'aucune requête active ne soit jamais préemptée.

### 2.4 Échange à chaud Multi-LoRA et bascule de poids sans famine (`exec::spec_and_lora`)

**`MultiLoraBatchDispatcher`** sert des dizaines de modèles fine-tunés clients au sein d'un **unique lot continu** avec **0 octet de duplication du modèle de base** :
1. Épingle un instantané immuable `Arc<AdapterOverlayBinding>` issu de `AdapterBank` de couche 4.
2. Regroupe les tokens du lot par `adapter_slot_id` dans des descripteurs GPU POD exacts de **48 octets `SgmvSegmentEntry`** (`SgmvBatchDescriptor`).
3. Exécute **1× GEMM de base figé partagé** (dense BF16/FP8 ou quantifié Q4/NVFP4) sur l'ensemble du lot, puis ajoute le delta bas rang `LoRA` / `DoRA` / `Steering` de chaque segment (`ΔW·x = (α/r) · B(A·x)`).

Lorsque le post-entraînement RL ou la CI publie de nouveaux poids de base, **`WeightHotSwapCoordinator`** bascule atomiquement la génération active (`WeightSwapReceipt`, 48B embarquant un `HalEventToken` de 24B) sans interrompre les flux en cours.

### 2.5 Décodage spéculatif et par diffusion de blocs (`exec::spec_and_lora` et `speculative_bridge`)

Le décodage autorégressif est limité par la bande passante mémoire (lire des dizaines de Go de poids pour générer 1 token). **`SpeculativeDecodeCoordinator`** (et **`FrontierSpeculativeBridge`**) transforme le décodage en une étape de vérification par lots limitée par le calcul en s'appuyant sur l'un des **8 modes `SpecDraftStrategy` intégrés** :

- **`DSparkConfidence`** (`DSparkConfidenceDrafter` L3 + `HardwareAwareConfidenceScheduler`) : Brouillon semi-AR RNN à portes bas rang qui ajuste dynamiquement la longueur de brouillon `K` à partir du roofline matériel et de la confiance par token.
- **`DFlashBlockDiffusion`** (`DFlashBlockDiffusionDrafter` L3) : Brouillon par diffusion de blocs non causal en 1 passe avec injection KV cible multi-couches.
- **`MtpChain`** (`MtpModuleChain` L3) : Têtes natives Multi-Token Prediction de DeepSeek-V3 / Raon attachées directement au tronc cible.
- **`TiDarSelfDraft`** : Vérification causale + brouillon bidirectionnel hybride en 1 seule passe avant.
- Les stratégies classiques **`DraftModel`**, **`MedusaHeads`**, **`EagleTree`** et **`PromptNgram`** (brouillon par recherche pour l'édition de code / RAG).

#### Garantie exacte d'échantillonnage par rejet sans perte

Étant donné `K` tokens brouillons `x_1, …, x_K` échantillonnés depuis la distribution brouillon `q(x)` et une seule passe avant cible par lots produisant `p(x_1), …, p(x_{K+1})` :
- Pour chaque position `i = 1..K`, tirez une variable uniforme déterministe `u_i ~ Uniform(0, 1)` depuis **`Philox4x32`** sans état (`StatelessTokenSampler`) et acceptez `x_i` ssi `u_i <= min(1, p(x_i) / q(x_i))`.
- Au premier rejet `j`, échantillonnez un token de correction résiduel depuis `norm(max(0, p(x) - q(x)))` et **rembobinez atomiquement À LA FOIS `KvCacheManager` (`KvRewindReceipt`) ET `PagedStatePool` (retour arrière d'instantané CoW SSM/SNN)** jusqu'à la position `j`.
- **Théorème mathématique** : Le flux de tokens résultant est **prouvé identique en distribution** à l'échantillonnage à partir du modèle cible seul — zéro dégradation de qualité, tout en offrant un débit de décodage 2 à 4× supérieur.

#### Choisir la bonne stratégie spéculative (`SpecDraftStrategy`)

| Stratégie | Params / Mémoire suppl. | Nécessite un checkpoint brouillon séparé ? | Meilleure charge et régime de lot |
| :--- | :--- | :---: | :--- |
| **`DSparkConfidence`** | Minuscule brouillon RNN à portes | Oui (brouillon léger) | Chat LLM interactif général (`batch 1–16`) ; `HardwareAwareConfidenceScheduler` adapte automatiquement `K` par token. |
| **`DFlashBlockDiffusion`** | Tête de bloc non causale légère | Oui (brouillon diffusion par blocs) | Raisonnement / longue génération CoT où 8–16 tokens brouillons parallèles amortissent les poids cibles lourds. |
| **`MtpChain`** | Têtes de projection MTP natives | Non (inclus dans DeepSeek-V3 / Raon) | Accélération native sans configuration dès que le checkpoint de base contient déjà les poids `MtpDepthHead`. |
| **`TiDarSelfDraft`** | 0 param suppl. | Non (auto-brouillon en 1 passe) | Modèles hybrides AR/diffusion (`TiDARRecipe`) vérifiant les tokens précédents tout en rédigeant simultanément le bloc suivant. |
| **`DraftModel`** | Petit modèle compagnon (ex. 1B pour 70B) | Oui (même tokéniseur requis) | Décodage spéculatif classique lorsqu'un petit modèle frère existe dans la même famille. |
| **`EagleTree` / `MedusaHeads`** | Arbre de caractéristiques / multi-têtes | Oui (têtes entraînées) | Haut taux d'acceptation sur les tâches de code/maths à basse température via vérification arborescente (`SpecTreeCandidate`). |
| **`PromptNgram`** | 0 param suppl. | Non | Édition de code, résumé RAG et réécriture de documents où les tokens de sortie recopient des segments du prompt. |

### 2.6 Contrôles de décodage et observabilité sans verrou (`core::decode`, `exec::telemetry`)

- **Échantillonnage déterministe et contraintes grammaticales** : `StatelessTokenSampler` (`Philox4x32` garantit des sorties invariantes à la taille du lot), `LogitProcessorChain` (`NoRepeatNGramLogitsProcessor`, `TypicalLogitsWarper`, `EpsilonLogitsWarper`, `EtaLogitsWarper`), **`GrammarBitmaskFsm`** à 32× `BitPackedWord` pour le décodage contraint JSON/regex sans surcoût, `StopCriteriaEvaluator` et `ByteVocabDetokenizer` UTF-8 en streaming.
- **Télémétrie sans verrou** : `LiveTelemetrySidecar` collecte des quantiles de latence **`LockFreeHdrHistogram`** à 256 compartiments (TTFT & TPOT p50/p95/p99) sur un **`BoundedTelemetryRing`** MPSC de Vyukov (`KvLayerTelemetryRec` 32B) et expose **`ServingSloSnapshot`** pour les autoscalers et `synop-inspect`.

### 2.7 Trace étape par étape : une itération complète du moteur

Pour voir comment tous les sous-systèmes de couche 5 s'imbriquent sans verrous ni blocages, suivons un pas à l'échelle de la milliseconde au sein de `ServingEngine` :

1. **Admission et vérification SLA** : Les requêtes entrantes arrivent dans `EngineCoreQueue` et passent par `AdmissionGovernanceController::admit`, qui applique les poids WFQ `TenantSlaPolicy` par locataire, les plafonds de requêtes en vol et les plafonds de pages KV (`FLAG_REJECT_ON_SLO_BREACH` ou `FLAG_ALLOW_PREEMPT`).
2. **Recherche dans le cache Radix de préfixes** : Pour chaque requête nouvellement admise, `PrefixRadixCache::match_prefix` parcourt l'arbre radix à quadruplet `(tokens, adapter_slot_id, mm_hash, kv_precision)` et rattache directement les `PagedBlockId` physiques existants à la `PagedKvBlockTable` de la séquence — économisant 100 % du calcul de pré-remplissage sur les pages correspondantes.
3. **Planification de l'itération** : `ContinuousBatchScheduler::plan_next_step` utilise `TokenBudgetPlanner` pour empaqueter `(tokens de décodage actifs) + (tranches de pré-remplissage découpées)` dans un seul `StepSchedulePlan`. Si `PagedKvPool` ne peut satisfaire les nouveaux baux de pages, `RadixEvictionGuard` récupère d'abord les pages préfixes inactives de priorité 8 ; ce n'est que si les blocs libres restent insuffisants que `PreemptionCoordinator` évince la séquence active la moins prioritaire.
4. **Exécution par lots + SGMV Multi-LoRA** : Le moteur d'exécution lance **1× passe du modèle de base figé** (compartimentée CUDA Graph via `DecodeGraphBucketRunner` pour les lots de décodage, ou `flash_attn_varlen` pour le pré-remplissage irrégulier) tandis que `MultiLoraBatchDispatcher` superpose à la volée les deltas d'adaptateurs `SgmvSegmentEntry` par requête.
5. **Vérification spéculative et retour arrière atomique** : Si la spéculation est active, `SpeculativeDecodeCoordinator` vérifie `K` tokens brouillons en une passe avant, exécute l'échantillonnage par rejet sans état `Philox4x32` et rembobine atomiquement à la fois `KvCacheManager` (`KvRewindReceipt`) et `PagedStatePool` (pour les modèles hybrides SSM/SNN) si le token `j < K` est rejeté.
6. **Filtrage grammatical, détokénisation et streaming** : `GrammarBitmaskFsm` masque les tokens invalides avant que `StatelessTokenSampler` ne sélectionne le token suivant, `StopCriteriaEvaluator` vérifie les séquences EOS/d'arrêt, `ByteVocabDetokenizer` émet de l'UTF-8 valide de manière incrémentale dans une trame `TokenStreamFrame` de 32 octets sur `ServingTransportPort`, et `LiveTelemetrySidecar` enregistre la latence du pas sans bloquer le chemin chaud.

---

## 3. Les 6 paradigmes de service (`exec::pipeline` et `exec::disagg`)

`PipelineRegistry` expose un trait uniforme `ServingPipeline` (`0 E0191`) à travers six paradigmes de déploiement en production :

| # | Paradigme de service | Pipeline / Primitives intégrés | Recette concrète de déploiement |
| :-: | :--- | :--- | :--- |
| **1** | **Streaming de tokens autorégressif** | `AutoregressivePipeline`, `ContinuousBatchScheduler`, `PagedKvPool`, `PrefixRadixCache`, `SpeculativeDecodeCoordinator` | LLM et VLM ; activez le pré-remplissage découpé (`TokenBudgetPlanner`), le KV paginé FP8/BF16, le cache de préfixes pour prompts système et le brouillon `MtpChain`/`DSparkConfidence`. |
| **2** | **Débruitage itératif / Flux et Diffusion discrète** | `DenoisingFlowPipeline` (`NoiseFlowScheduler`, `DenoisingTrajectorySlot`), `DiscreteDiffusionPipeline` (`LLaDA`/`TiDAR`) | Image/Vidéo DiT, Flux, SD3 Rectified Flow, générateurs DMD2/sCM en 1–4 pas ; épinglez les graines `Philox4x32` par requête pour des graines reproductibles sur les pas CFG par lots. |
| **3** | **Audio / Parole, Rollout du monde et Contrôle temps réel** | `AutoregressivePipeline` (Encodeur-Décodeur/Codec-LM), `WorldRolloutPipeline`, `RealtimeControlPipeline` (`ActionSafetyBounds` + arrêt d'urgence NaN) | ASR streaming Whisper/Conformer-RNNT, rollouts latents Cosmos/Genie, ou boucles de contrôle robotique VLA 10–500 Hz avec SLA d'échéance dure à la microseconde suivis par `LockFreeHdrHistogram`. |
| **4** | **Lots d'embeddings et de reranking** | `EncoderPipeline` (`MeanPool` / `ClsPool` / `LastTokenPool` + normalisation L2) | Encodeurs bidirectionnels BERT, XLM-R, BGE et E5 à haut débit ; désactivez l'allocation KV (`total_blocks = 0`) et maximisez l'empaquetage irrégulier `flash_attn_varlen`. |
| **5** | **Prefill / Decode désagrégé** | `DisaggregatedKvTransferPort`, `DisaggConfig`, `KvTransferBackend`, `CoalescedPageRun` (32B), `handle_peer_abort` | Un **Pool Prefill** dédié (limité par le calcul, hauts TFLOPS) diffuse des plages de pages KV coalescées couche par couche vers un **Pool Decode** (limité par la bande passante, grande capacité HBM) ; les abandons de pairs libèrent proprement les baux sans défaillances en cascade. |
| **6** | **Binaire unique Edge / Mobile / Jeu** | `GgufWeightSource` (`Q4_0`/`Q4_K`), `ServingEngine`, `InMemoryFrameTransport` (`TokenStreamFrame` 32B) | Binaire unique sans dépendance sur CPU AVX2/NEON, Apple Metal UMA, Android AAR, iOS XCFramework, Unity UPM et Unreal Engine 5 (`-fno-exceptions -fno-rtti`). |

#### Zoom approfondi : Prefill/Decode désagrégé et sûreté temps réel dur

- **Service désagrégé (`exec::disagg`)** : Les longs prompts sont limités par le calcul alors que le décodage est limité par la bande passante HBM. Les séparer entre pools Prefill (`DisaggRole::Prefill`) et Decode (`DisaggRole::Decode`) empêche les pics de TTFT de dégrader la TPOT. `DisaggregatedKvTransferPort` fusionne les indices de pages contigus en descripteurs **`CoalescedPageRun`** de 32 octets, vérifie les autorisations de slab distantes (`VerifiedRemoteSlabGrant`) et diffuse les couches KV de manière asynchrone via `KvTransferBackend` (RDMA/NVLink/IPC/InProcess). Si un pair plante en plein vol, `handle_peer_abort` renvoie un `PeerAbortReport` et libère chaque bloc loué de manière déterministe.
- **Contrôle VLA et robotique temps réel dur (`RealtimeControlPipeline`)** : Pour les boucles de contrôle physique à 10–500 Hz, des sorties `NaN` silencieuses ou des deltas de couple non bornés sont physiquement dangereux. `RealtimeControlPipeline` applique des SLA d'échéance à la microseconde, écrête chaque tronçon d'action prédit à travers **`ActionSafetyBounds`** (`lower`, `upper` et `max_abs_delta` par pas) et déclenche un repli d'arrêt d'urgence déterministe à vitesse nulle sur tout tenseur non fini.
- **Sortie structurée contrainte (`GrammarBitmaskFsm`)** : Construit à partir de 32× ensembles de bits `BitPackedWord` de couche 0, `GrammarBitmaskFsm` applique des masques exacts de schéma JSON ou de grammaire d'appels d'outils directement sur les logits en quelques microsecondes — zéro retour arrière regex Python ni synchronisation hôte-périphérique supplémentaire.

---

## 4. Exemples fonctionnels de bout en bout

### 4.1 Python : KV paginé + Cache Radix de préfixes à quadruplet + Batching continu + Échantillonnage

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

### 4.2 Rust : Composer `ServingEngine` avec Multi-LoRA et vérification spéculative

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

## 5. Liste de contrôle de réglage de configuration en production

| Paramètre | Point de départ recommandé | Compromis de réglage |
| :--- | :--- | :--- |
| **`page_size_tokens`** | `16` (forte charge décodage) ou `32` (pré-remplissage long contexte) | Des pages plus petites réduisent le gaspillage en fin de séquence et affinent la granularité du cache préfixe ; des pages plus grandes améliorent la coalescence mémoire de `paged_attention_splitk`. |
| **Précision KV (`KvBlockQuantDesc`)** | `BF16` de référence → `FP8` (`E4M3FN`) pour contextes ≥32k | Divise par deux la VRAM KV et double le nombre max de séquences concurrentes ; validez la perplexité sur des évaluations aiguille-dans-une-botte-de-foin avant activation. |
| **Budget de pré-remplissage découpé (`TokenBudgetPlanner`)** | `1024–2048` tokens/pas (interactif) / `4096+` (batch hors ligne) | Des budgets réduits resserrent la TPOT p99 de décodage lors d'arrivées de longs prompts ; des budgets plus élevés augmentent l'utilisation TFLOPS en pré-remplissage. |
| **`max_cached_pages` (`PrefixRadixCache`)** | `25–50%` des blocs `PagedKvPool` | Peut être dimensionné de manière agressive sans risque, car l'éviction de priorité 8 récupère automatiquement les blocs de préfixes inactifs avant toute préemption. |
| **Anticipation spéculative (`max_draft_tokens`)** | `4–6` (`MtpChain` / `DSparkConfidence`) ou `8–16` (`DFlashBlockDiffusion`) | Augmentez lorsque la taille de lot est petite (1–8, limitée par la bande passante) ; réduisez ou laissez `HardwareAwareConfidenceScheduler` réguler automatiquement aux grandes tailles de lot (32+). |
| **Compartiments CUDA Graph (`DecodeGraphBucketRunner`)** | Puissances de 2 (`1, 2, 4, 8, 16, 32, 64`) | Élimine le surcoût de lancement CPU pour le décodage à petits lots tout en gardant bornée l'empreinte VA du pool privé. |

#### Formule étape par étape de dimensionnement de capacité du pool KV

Avant de déployer un modèle en production, dimensionnez `PagedKvPool::new(qdesc, total_blocks)` à partir de votre budget mémoire matériel plutôt que de deviner :

1. **Calculez la VRAM KV disponible** :
   ```text
   KV_Budget_Bytes = Total_GPU_VRAM - Model_Weight_Bytes - LoRA_Bank_Bytes - Activation_And_Graph_Headroom (typically 2–4 GB)
   ```
2. **Calculez les octets exacts par page KV** (`qdesc.block_bytes` pour le GQA standard, ou taille de page latente compressée pour MLA) :
   ```text
   Block_Bytes_GQA = 2 (K & V) * num_layers * page_size_tokens * num_kv_heads * head_dim * dtype_bytes
   Block_Bytes_MLA = num_layers * page_size_tokens * (d_c + d_rope) * dtype_bytes
   ```
3. **Déduisez `total_blocks` et la capacité maximale de tokens concurrents** :
   ```text
   total_blocks       = floor(KV_Budget_Bytes / Block_Bytes)
   max_kv_tokens_pool = total_blocks * page_size_tokens
   ```
4. **Définissez les garde-fous** : Fixez `max_cached_pages` de `PrefixRadixCache` à `25–50%` de `total_blocks`, configurez `max_kv_pages` par locataire dans `TenantSlaPolicy`, et surveillez `ServingEngine::slo_snapshot()["kv_used_pages"]` + `PrefixCacheMetrics` sous charge de pointe synthétique avant d'ouvrir le trafic de production.

*Exemple (RTX 6000 Ada 48 Go servant un modèle GQA-8 8B en BF16, 32 couches, `head_dim = 128`, `page_size_tokens = 16`, KV `BF16`)* :
- Les poids (`16 GB`) + marge (`4 GB`) laissent `28 GB` pour le cache KV.
- `Block_Bytes_GQA = 2 * 32 * 16 * 8 * 128 * 2B = 2,097,152 B` (exactement **2 MiB / page**).
- `total_blocks = 28 GiB / 2 MiB = 14,336 pages` → **`229,376` tokens KV concurrents** (soit 56 utilisateurs simultanés en contexte 4k, ou >110 utilisateurs avec KV FP8).

---

## 6. Guide de dépannage courant du service d'inférence

| Symptôme | Cause racine probable | Solution concrète dans `synop-serve` |
| :--- | :--- | :--- |
| **OOM du pool KV / Pics soudains de préemption** | `PagedKvPool` sous-dimensionné pour des rafales de `max_new_tokens`, ou fuite de `PageLeaseGuard` sur des flux abandonnés. | Basculez les blocs KV en `FP8` (ou utilisez MLA `absorbed_mla_paged_attention`), plafonnez `max_kv_pages` par locataire dans `TenantSlaPolicy` et vérifiez que `KvCacheManager::used_pages` retombe à 0 après abandon d'un flux. |
| **Latence de queue en pré-remplissage (pics p99 TTFT)** | Prompts de plusieurs milliers de tokens non découpés bloquant les itérations de décodage, ou défauts de cache sur prompts système partagés. | Activez le pré-remplissage découpé via `TokenBudgetPlanner` (budget `1024–2048` tokens) et vérifiez le taux de succès de `PrefixRadixCache` (`PrefixCacheMetrics`) ; contrôlez que les prompts système s'alignent proprement sur les bornes `page_size_tokens`. |
| **Désaccord de rang LoRA / emplacement d'adaptateur** | `adapter_slot_id` de la requête non enregistré dans `AdapterBank`, ou rang LoRA `r` dépassant le tampon de segment configuré du dispatcher. | Inspectez les emplacements actifs de `MultiLoraBatchDispatcher`, confirmez que `AdapterId::as_overlay_tag()` correspond aux `AdapterLayerWeights` chargés et vérifiez que `max_active_adapters_per_batch` couvre le nombre de locataires concurrents. |
| **Faible taux d'acceptation spéculatif (< 40 %)** | Décalage de distribution entre brouillon et modèle cible, température d'échantillonnage élevée (`T > 1.0`) ou saturation à grands lots où le coût de vérification dépasse le gain. | Activez `HardwareAwareConfidenceScheduler` (`DSparkConfidence`) pour raccourcir automatiquement la longueur `K` sur les tokens peu confiants, passez à `MtpChain`/`DFlashBlockDiffusion` en distribution ou désactivez la spéculation au-delà d'une taille de lot de 32. |
| **Effondrement du cache de préfixes (0 % de succès)** | Horodatages/UUID dynamiques placés au token 0 du prompt système, ou `ModalityHash` / `adapter_slot_id` discordant dans `RadixEdgeKey`. | Déplacez les métadonnées dynamiques par requête à la **fin** du prompt afin que les instructions statiques restent alignées en préfixe, et vérifiez que les entrées de `modality_hash` sont déterministes pour des images identiques. |
| **Blocage du pool désagrégé après plantage d'un worker** | Bail de transfert KV distant obsolète laissé ouvert lorsqu'un pair prefill ou decode se déconnecte en plein transfert. | Veillez à ce que les moniteurs de santé transport invoquent `DisaggregatedKvTransferPort::handle_peer_abort` pour inspecter `PeerAbortReport` et libérer immédiatement les pages `InFlightKvTransfer` orphelines. |

---

## 7. Liste de vérification rapide (Couches 4–5)

Exécutez ces tests isolés sur CPU pour vérifier les 31 recettes de modèles, les tokéniseurs, les forks d'état CoW, les pools KV paginés, les arbres radix de préfixes, le dispatch multi-LoRA, la vérification spéculative et la gouvernance de service :

```bash
# 1. Pure-Rust Layer 4 & Layer 5 test suites
CUDA_VISIBLE_DEVICES= cargo test -p synop-model -p synop-serve

# 2. End-to-end Python parity for Layer 4 (31 recipes, tokenizers, GATE-07) & Layer 5 (serve)
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_layer4_5.py \
  tests/python/test_wave4_parity.py tests/python/test_wave6_parity.py
```

---

Pour les liaisons de service C99/C++20, C#/.NET/Unity, TypeScript, Java/Kotlin et Android/iOS, consultez [08 — Interopérabilité polyglotte et moteurs de jeu/mobile](08-polyglot-interop-and-engines.md). Pour les pipelines de post-entraînement RL qui basculent à chaud les poids mis à jour dans `ServingEngine`, consultez [05 — RL universel et post-entraînement](05-universal-rl-and-post-training.md).
