# 04 — Modèles et service d'inférence à haut débit (`synop-model` & `synop-serve`)

Les couches 4 et 5 fournissent des registres de modèles intégrés, une gestion d'état d'exécution zéro copie, une tokénisation multilingue et des pipelines de service de niveau production couvrant **6 paradigmes d'inférence**.

---

## 1. Couche 4 — Catalogue d'architectures de modèles intégrées (`synop-model`)

`synop-model` embarque **plus de 31 recettes de modèles intégrées** couvrant le texte, la vision, l'audio, la vidéo, la 3D, le multimodal, les modèles à espace d'états et les architectures impulsionnelles, accompagnées d'un conteneur d'état d'exécution Copy-on-Write (`CoW`) et d'un hachage d'intégrité des paramètres Blake2b.

### Familles de modèles prises en charge

| Modalité / Paradigme | Familles intégrées |
| :--- | :--- |
| **LLM autorégressifs** | Llama (1/2/3/4), Qwen (2/2.5/3), Mistral, Gemma (1/2/3), DeepSeek (V2/V3 MLA + MoE), Mixtral, GPT-2, GPT-NeoX, Phi |
| **Linéaires / Hybrides / SSM** | Mamba, Mamba-2 (SSD), RWKV-7, Gated DeltaNet, Hybrid Transformer-SSM, TTT-Linear, H-Net |
| **Vision et multimodal** | ViT, DINOv2, SigLIP, CLIP, ConvNeXt, Vision-Language (`VLM`), Deformable DETR |
| **Diffusion et Flow Matching** | DiT, Flux, SD3 / Rectified Flow, Video DiT, Discrete Block Diffusion |
| **Audio et parole** | Whisper, Conformer-RNNT, Speech Codec-LM (RVQ/FSQ multi-codebook) |
| **3D / Scientifique / SNN** | Instant-NGP NeRF, 3DGS, FNO-2D, Equivariant GNN, Spikformer / AELIF SNN |

### Tokéniseurs et poids (`synop-model` + `synop-io`)
- **Tokéniseurs Rust natifs** : tokéniseurs BPE sans dépendance (niveau octet / TikToken / HuggingFace `tokenizer.json`), WordPiece et Unigram/SentencePiece avec prise en charge des tokens spéciaux et des modèles de conversation (chat templates).
- **Chargement de poids zéro Pickle** : chargement direct mappé en mémoire depuis **Safetensors** et **GGUF v3** (`Q4_0`, `Q4_K`, `Q6_K`, `Q8_0`, `BF16`, `F16`, `F32`, `FP8`) avec validation de forme/dtype/finitude et attachement à chaud d'adaptateurs LoRA (`adapter.rs`).
- **État d'exécution CoW** : KV-cache clonable, états SSM récurrents et surcouches d'adaptateurs via des handles `Arc` Copy-on-Write en $O(1)$.

---

## 2. Couche 5 — Moteur de service en production (`synop-serve`)

`synop-serve` offre un moteur d'inférence embarquable en Rust pur, conçu pour un service à faible latence et haut débit sans dépendances C++ externes.

### Sous-systèmes de service cœur

```mermaid
flowchart LR
    REQ["Requêtes entrantes<br/>(Texte / Image / Vidéo / Audio)"] --> SCH["Ordonnanceur<br/>Continuous Batching"]
    SCH --> RAD["Prefix Radix Cache<br/>(KV de prompt partagé)"]
    SCH --> PKV["Allocateur de blocs Paged KV<br/>(Zéro fragmentation)"]
    SCH --> LORA["Routeur Multi-LoRA<br/>(Adaptateurs par requête)"]
    RAD & PKV & LORA --> EXEC["Moteur d'exécution<br/>(Prefill / Decode / Désagrégé)"]
    EXEC --> SPEC["Vérificateur spéculatif<br/>(DSpark / DFlash / MTP)"]
    SPEC --> OUT["Sortie en streaming + Télémétrie"]
```

- **Ordonnanceur Continuous Batching** : ordonnancement par itération au niveau du token avec préemption, prefill segmenté (chunked prefill), files de priorité et suivi des SLA de latence.
- **Paged KV Cache** : blocs KV physiques de taille fixe mappés via des tables de blocs par séquence (`paged_attention_splitk` et `absorbed_mla_paged_attention`), éliminant la fragmentation mémoire externe.
- **Prefix Radix Cache** : partage automatique des préfixes entre prompts système, modèles few-shot et déploiements tree-of-thought (zéro calcul de prefill redondant).
- **Échange à chaud Multi-LoRA** : sert simultanément plusieurs adaptateurs LoRA affinés au sein d'un même lot continu.
- **Ébauche spéculative et par diffusion par blocs** :
  - `DSparkConfidenceDrafter` (ébauche spéculative conditionnée par la confiance)
  - `DFlashBlockDiffusionDrafter` (ébauche parallèle par diffusion par blocs)
  - `MtpModuleChain` (têtes de prédiction multi-tokens)
  avec échantillonnage par rejet exact afin que les distributions de sortie demeurent mathématiquement identiques au modèle cible.

### 6 paradigmes de service

1. **Streaming autorégressif de tokens** (LLM et VLM avec Paged KV + décodage spéculatif)
2. **Débruitage itératif / échantillonnage de flux** (Image/Video DiT, Flux, Rectified Flow, générateurs en quelques étapes DMD2/sCM)
3. **Encodeur-décodeur / streaming audio** (Whisper, Conformer-RNNT, Audio-LM multi-codebook)
4. **Lots d'embeddings et de reclassement (reranking)** (encodeurs bidirectionnels à haut débit)
5. **Prefill / Decode désagrégés** (pools de prefill et de décodage séparés connectés par transfert KV)
6. **Service embarqué / Edge en binaire unique** (service quantifié GGUF `Q4_0`/`Q4_K` sur CPU, Metal UMA, Android JNI, iOS, Unity et Unreal Engine 5)

---

## 3. Exemple rapide (Python)

```python
import synop.serve as ss

# Configure continuous batching + paged KV serving engine
cfg = ss.EngineConfig(max_batch_size=32, max_seq_len=4096, kv_block_size=16)
print(cfg)
```

Pour les API complètes de service en C99/C++20, C#, TypeScript et Java, consultez [08 — Interopérabilité polyglotte et moteurs de jeu / mobile](08-polyglot-interop-and-engines.md).
