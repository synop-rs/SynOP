# 03 — Kern-Stack: HAL, Compute, Autograd, NN & Domänen

:::tldr
- **Ziel** | Durch SynOPs reinen Rust-Numerikkern von `synop-dtype` über Hardware-PAL, Compute-Kernel, verteiltes Sharding, SSA-JIT, Autograd bis zu den Domänen-Crates navigieren.
- **Reihenfolge** | Azyklischer DAG: Fundament (`synop-dtype`, `synop-opschema`) → Schicht 0 (`synop-hal`) → Schicht 1/1.5 (`synop-compute`, `synop-dist`, `synop-graph`) → Schicht 2 (`synop-tensor`, `synop-io`) → Schicht 3 (`synop-autograd`, `synop-nn`, `vision`/`audio`/`3d`).
- **Garantie** | Null externe Laufzeit-Crates, `#![forbid(unsafe_code)]` oberhalb der Hardwaregrenzen und keine zirkulären Rebuilds.
:::

---

## 1. Kern-Ausführungsstack

SynOP erzwingt einen strikt azyklischen Crate-DAG von Bare-Metal-`#![no_std]`-Skalartypen bis hin zu multimodalen neuronalen Schichten. Hardware-`unsafe` bleibt in `synop-hal` und Low-Level-Kernel-Brücken isoliert, sodass Änderungen an `synop-nn` niemals tiefere Ebenen neu kompilieren.

```mermaid
flowchart TD
    subgraph FND["Fundament &amp; Hardware-PAL"]
        DTYPE["synop-dtype<br/>33 DTypes &amp; 26 Quant"]
        SCHEMA["synop-opschema<br/>63 Kern-Ops SSOT"]
        HAL["synop-hal<br/>13-Zeilen-PAL &amp; 6 Backends"]
        DTYPE --> HAL
        SCHEMA --> HAL
    end

    subgraph COMP_AUTO["Compute, Skalierung &amp; Autograd"]
        COMP["synop-compute<br/>Allokator, FlashAttn, Scans"]
        DIST["synop-dist &amp; synop-graph<br/>DTensor/FSDP2 &amp; SSA-JIT"]
        TIO["synop-tensor &amp; synop-io<br/>Linalg/Sparse &amp; Mmap-IO"]
        AUTO["synop-autograd<br/>4 Diff-Modi &amp; 12 Optimierer"]
        COMP --> TIO
        COMP --> AUTO
        DIST --> AUTO
        TIO --> AUTO
    end

    subgraph NN_DOM["NN &amp; Domänen"]
        NN["synop-nn<br/>LLM, MoE, SNN &amp; GNN"]
        VIS["synop-vision<br/>ViT, Swin, RoIAlign"]
        AUD["synop-audio<br/>STFT, Conformer, RVQ"]
        D3["synop-3d<br/>3DGS, HashGrid-NeRF"]
        NN --> VIS
        NN --> AUD
        NN --> D3
    end

    HAL --> COMP
    HAL --> DIST
    AUTO --> NN
```

:::cards
@card [DTYPE] Logische vs. physische Speicherung
`synop-dtype` trennt logische Elemente (33 `ScalarDType`s) von der 8-Byte-`StorageFormat`-Packung (`Dense`, `BlockQuantized`, `PackedSubByte`, `BitPacked1`, `CustomFloat`, `CustomQuant`). Enthält deterministisches `PhiloxRng`/`Philox4x32` und `NaN`-ablehnende Newtypes (`FiniteF32`..`LogProbF32`).

@card [SSOT] 63 Kern-Ops & 6-Sprachen-Codegen
`synop-opschema` verankert 63 Operatoren über 14 hex-segmentierte Domänen in einer 64B-ausgerichteten `.rodata`-`CORE_OP_TABLE` + 7 KiB $O(1)$-`CORE_OP_SLOTS` mit `OpFlags(u64)`, `FiveAxisNumericPolicy` und ARM64-sicherem `SymDim`. `synop-xtask codegen` synchronisiert Rust, Python, TS, C99/C++20, C# und Java/Kotlin.

@card [PAL] 13-Zeilen-OS-Firewall & kein OpenMP
Außerhalb von `synop-hal::pal` existiert kein einziges `#[cfg(target_os)]`. Dynamisches Treiberladen (`DynamicLib`), W^X-JIT-Pages (`WxCodeBuffer`), `ForkGuard`, lockfreier `CpuWorkStealingPool` (kein `libgomp`/`libiomp5`), `DenormalGuard` und 24B-`HalEventToken` isolieren jedes OS und jeden Beschleuniger.

@card [KERNELS] FlashAttn 1–4, Quant & Scans
`ComputeContext` koppelt einen `ExecutionStream` mit einem Zweierpotenz-`CachingAllocator` (`PooledBuffer`), automatisch gewählter FlashAttention 1–4 (`wgmma`/`tcgen05`), absorbierter MLA-Paged-Attention, 26-Schema-Quantisierungs-Matmuls und linearzeitigen Assoziativ-/SSM-Scans.
:::

---

## 2. Ablauf eines Forward-Backward-Trainingsschritts

Jeder Trainingsschritt durchläuft `DenseTensor`, gepoolte Kernel, Reverse-Mode-`Tape` und `VerifiedGrads`, damit kein einzelner `NaN`- oder `Inf`-Gradient jemals Optimierer-Momente beschädigen kann.

```mermaid
sequenceDiagram
    autonumber
    participant User as Benutzer-Code
    participant Tensor as DenseTensor
    participant Alloc as Allokator / Kernel
    participant Tape as AutogradTape
    participant VGrads as VerifiedGrads
    participant Opt as Optimierer

    User->>Tensor: Eingabe- &amp; Leaf-Tensoren erstellen
    User->>Tape: tape.leaf(x) &amp; forward_train()
    Tape->>Alloc: Fusionierten Kernel starten (PooledBuffer)
    Alloc-->>Tape: Ausgabetensor + VJP-Kontext
    User->>Tape: mse_loss() &amp; backward_from_loss()
    Tape-->>VGrads: GradStore an try_from_slice()
    Note over VGrads: Blockiert jedes NaN / Inf vor Gewichts-Update
    VGrads->>Opt: step_verified(params_mut, verified)
    Opt-->>User: Aktualisierte Parameter
```

:::steps
#### 1. Tensoren allozieren & Leaves registrieren
Erzeugen Sie `DenseTensor`-Puffer über den geräteunabhängigen Zweierpotenz-`CachingAllocator` (RAII `PooledBuffer`) und hängen Sie Eingaben und Parameter per `tape.leaf(...)` an ein frisches `Tape`.

#### 2. Forward-Kernel ausführen & VJP-Graph aufzeichnen
Rufen Sie `layer.forward_train(...)` auf, um fusionierte `synop-compute`-Kernel (`flash_attn_dispatch`, `rmsnorm`, `rope`, `swiglu`, `ssm_scan`) auszuführen und dabei leichtgewichtige Backward-Closures auf dem `Tape` festzuhalten.

#### 3. Loss berechnen & differenzieren
Werten Sie das skalare Ziel aus (`tape.mse_loss`) und füllen Sie den `GradStore` per `tape.backward_from_loss(loss_id)`. Begrenzen Sie Normen mit `clip_grad_norm_` oder skalieren Sie Mixed-Precision-Losses mit `GradScaler` und `GradAccumulator`.

#### 4. Mit `VerifiedGrads` absichern & Optimierer ausführen
Kapseln Sie rohe Gradienten in `VerifiedGrads::try_from_slice(&raw_grads)` und rufen Sie `opt.step_verified(...)` auf (mit einem der 12 Optimierer und 9 LR-Scheduler wie `CosineWarmupScheduler` oder `OneCycleLR`).
:::

:::tabs group=lang
@tab [py] Python (synop.autograd + synop.nn)
```python
import synop
from synop import autograd, nn

x = synop.Tensor.from_list([1.0, 2.0, -1.0, 0.5, 0.25, -0.5], [2, 3])
target = synop.Tensor.from_list([2.0, -1.0, 0.5, 1.5], [2, 2])
layer = nn.Linear(3, 2, bias=True, seed=123)
w, b = layer.weight, layer.bias

opt = autograd.AdamW([w, b], lr=0.05, weight_decay=0.01)
sched = autograd.CosineWarmupScheduler(base_lr=0.05, min_lr=0.005, warmup_steps=2, total_steps=10)

for step in range(10):
    opt.set_lr(sched.lr_at(step))
    layer.set_weight(w); layer.set_bias(b)
    tape = autograd.Tape()
    tx = tape.leaf(x, requires_grad=False)
    ty, leaves = layer.forward_train(tape, tx)
    loss, loss_id = tape.mse_loss(ty, target)
    grads = tape.backward_from_loss(loss_id)
    _, clipped = autograd.clip_grad_norm([grads.get(leaves[0]), grads.get(leaves[1])], max_norm=1.0)
    w, b = opt.step([w, b], clipped)
```

@tab [rs] Rust (synop_autograd + synop_nn)
```rust
use synop_autograd::{AdamW, AdamWConfig, Optimizer, Tape, VerifiedGrads};
use synop_compute::ComputeContext;
use synop_nn::Linear;

fn train_step(ctx: &ComputeContext, layer: &mut Linear, opt: &mut AdamW, x: &DenseTensor, y: &DenseTensor) {
    let mut tape = Tape::new();
    let tx = tape.leaf(x.clone(), false);
    let (pred, param_leaves) = layer.forward_train(ctx, &mut tape, &tx).unwrap();
    let (_loss, loss_id) = tape.mse_loss(ctx, &pred, y).unwrap();
    let grads = tape.backward_from_loss(ctx, loss_id).unwrap();
    let raw_grads: Vec<_> = param_leaves.iter().map(|id| grads.get(*id).unwrap().clone()).collect();
    // VerifiedGrads guarantees zero NaN/Inf gradients ever reach parameter memory
    let verified = VerifiedGrads::try_from_slice(&raw_grads).expect("non-finite gradient!");
    opt.step_verified(ctx, layer.params_mut(), verified).unwrap();
}
```
:::

---

## 3. Eager vs. kompilierter Graph & Präzisions-Abwägungen

Nutzen Sie Eager-Tape-Ausführung für dynamischen Kontrollfluss und Debugging, oder senken Sie heiße Traces über `synop-graph` für fusionierte Kernel, hazard-freie statische Speicherplanung und Zero-Warmup-AOT-Bundles ab.

:::compare
@col a Eager-Tape (`synop-autograd`)
- **Ausführung**: Direkter `Tier 0`-Dispatch über `ComputeContext`; bewältigt dynamische Verzweigungen, Ragged Batches und H-Net-Routing ohne Guard-Misses.
- **4 Differenzierungsmodi**: Reverse `Tape`/`TrackedTensor`, Forward `DualTensor`/`jvp`/`HvpLinearOperator`/`kth_directional_derivative`, implizit `ImplicitIftSolver` ($O(1)$-Speicher für DEQs/QPs) sowie `NeuralOdeAdjoint`/`pinn_pde_derivatives`.
- **Speicherkontrolle**: Kombiniert mit Binomial-Revolve-Activation-Checkpointing ($O(\log T)$-Speicher bei langen sequenziellen Scans).

@col b Statischer SSA-Graph (`synop-graph`)
- **4-Stufen-Pipeline**: `GraphTracer` → Arena-SSA-`IrGraph` → `dce_pass` & epochenbegrenzter `cse_pass` → `fusion_pass`/`general_fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`, `FusedRegionIr`) → `MemoryPlanner` (`StorageLoc::Slot(i)` + `PointsToAliasDb::verify_hazard_free()` als Beweis gegen WAW/WAR-Überlappungen).
- **Gestuftes JIT (`TieredJitEngine`)**: Tier 1 getracedes Replay (`GuardKey7Layer` / `SymbolicGuardCache`); Tier 2 NVRTC + `CudaGraphService` (`GraphExecutor`) oder x86_64-AVX2-W^X-JIT (`emit_x86_64_avx2_kernel`).
- **Zero-Warmup-AOT**: Tier 3 (`JitTier::Tier3AotFrozen`) exportiert und lädt prüfsummengesicherte `SYNPAOT3`-Binärbundles mit vorkompilierten Artefakten.
:::

### Auswahl von FP8- & blockquantisierter Präzision

| FP8-Format | Bits (E/M) & Bereich | Standardrolle | Hardware- / Codec-Hinweis |
| :--- | :--- | :--- | :--- |
| **`F8E4M3FN`** | 4E / 3M, max `448.0`, kein Inf | Forward-Aktivierungen & Gewichte | Standard auf NVIDIA Hopper/Blackwell; zusätzliche Mantisse schützt die Perplexität. |
| **`F8E5M2`** | 5E / 2M, max `57344.0`, IEEE Inf/NaN | Backward-Gradienten (`dY`, `dX`) | Großer Dynamikbereich verhindert Gradienten-Underflow im Training. |
| **`F8E8M0FNU`** | 8E / 0M, reine Skala $2^{e-127}$ | Gemeinsamer Block-Exponent (`MXFP4`/`6`/`8`) | Reine Shift-Exponentenaddition in OCP-Microscaling-Hardware. |
| **`F8E4M3FNUZ` / `F8E5M2FNUZ` / `F8E4M3B11FNUZ`** | Varianten ohne negative Null | AMD CDNA3 (MI300), Graphcore/Gaudi | `Fp8Codec` bietet verzweigungsfreie 8-Lane-SWAR-NaN-Checks für alle 9 FP8-Formate. |

Die Größe blockquantisierter Puffer wird überlauf- und ausrichtungsgeprüft ohne Laufzeitkosten über `StorageFormat::BlockQuantized(scheme).checked_byte_size(numel)` berechnet (gestützt auf `QuantBlockSpec` und `BlockAlignmentGuard`):

$$
\text{Total Bytes} = \frac{N_{\text{params}}}{\text{block\_elements}} \times \left(\text{data\_block\_bytes} + \text{per\_block\_scale\_bytes}\right)
$$

---

## 4. Domänenmodule (`synop-nn`, `vision`, `audio`, `3d`)

Wechseln Sie die Tabs, um die neuronalen Schicht-3-Bausteine für Sequenz/LLM/SNN/GNN, Computer Vision, Audio-DSP und 3D Neural Rendering zu erkunden.

:::tabs group=domain
@tab [nn] Kern-NN, LLM, SNN & GNN
- **Attention & Sequenz**: `Linear`, `QuantizedLinearQ4_0`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention` (MHA/GQA/MQA), `UniversalAttention` (MHA/GQA/MQA/MLA + RoPE/ALiBi/Partial-RoPE), `SparseAttentionBlock` (`AvgPoolCompressor`, `SoftmaxPoolCompressor`, `FpsL2KMeansCompressor`), `LinearAttention`, `SsmBlock`, `TttLinearBlock`, `LlamaBlock`, `LoopedTransformerBlock`, `ConditionedDiTBlock`, `KvCache`.
- **MoE & Manifold-Highways**: `MoeLayer`, `UniversalMoeBlock` (`SharedExpertBranch`, `SwiGluExpertBank`, DeepSeek-artiger `AuxLossFreeBiasState`, `LatentBottleneckProjector`); `StandardResidual`, `GatedResidualConnection`, `AttentionResidualConnection`, `HyperConnection`, `ManifoldHyperConnection` ($O(1)$-`RaonHelmertRadialProjector` oder `SinkhornKnoppProjector`).
- **Speicher & Spekulation**: `EngramMemoryBlock` (Multi-Head-N-Gramm-LUT), `HNetBlock` (`DynamicChunkRouter`), `DSparkConfidenceDrafter`, `DFlashBlockDiffusionDrafter`, `MtpDepthHead` / `MtpModuleChain`.
- **Spiking Neural Networks (`synop-nn::snn`)**: `LifNeuron`, `PlifNeuron`, `AlifNeuron`, `AelifNeuron`/`AelifSpikingBlock` (fusioniert `aelif_step`/`aelif_step_bwd`), `IzhikevichNeuron`, multiplikationsfreies `BitPackedSpikeLinear` (`BitPackedWord` + `ActiveBitIter` + `bitpacked_spike_matmul`), `SpikformerBlock`, $O(1)$-Speicher-`EpropLinear` und lokale `StdpSynapse`.
- **GNN & Scientific (`synop-nn::gnn`, `specialized`, `scientific`)**: `GcnConv`, `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GlobalGraphPool`, `GraphTransformerGpsBlock` (über CSR-`GraphBatch`); E(3)/SE(3)-`EquivariantTpLayer` (`spherical_harmonics_l012` + `e3_cg_tp`); komplexe `C64`-`Fno2dBlock` / `SpectralConv1d` / `SpectralConv2d`.

```python
import synop
from synop import nn

# Step a Parametric LIF neuron with fast-sigmoid surrogate gradients & soft reset
plif = nn.PlifNeuron(4, init_beta=0.8, threshold=1.0, surrogate="fast_sigmoid", reset_mode="soft")
current_in = synop.Tensor.from_list([1.5, 0.2, 2.0, 0.0], [1, 4])
v_mem = synop.Tensor.zeros([1, 4])
spikes, v_next, _ = plif.step(current_in, v_mem)
assert spikes.tolist() == [1.0, 0.0, 1.0, 0.0]
```

@tab [vision] Vision (synop-vision)
Reines Rust-Äquivalent zu `torchvision` + `timm` ohne externe Bildverarbeitungs-Laufzeitabhängigkeiten.

| Kategorie | Primitive & Blöcke |
| :--- | :--- |
| **Augmentierungs-Pipelines** | `VisionTransforms`, `VisionPipeline` (Crop, Flip, Color Jitter, Normalize, Mixup, CutMix) |
| **Detektion & Spatial-Ops** | `roi_align_2d`, `nms_2d`, `box_iou_matrix`, `giou_loss_boxes`, `grid_sample_2d`, Swin-`window_partition_2d` / `window_reverse_2d` |
| **Backbone- & Neck-Blöcke** | `PatchEmbed2d`, `VitVisionBlock`, `ConvNeXtBlock`, `SwinTransformerBlock`, `MbConvBlock`, `SqueezeExcite2d`, `FeaturePyramidNetwork`, `DeformConv2d` (`DCNv2–v4`) |

@tab [audio] Audio-DSP (synop-audio)
Reines Rust-Äquivalent zu `torchaudio`, das Signalverarbeitungs-Frontends mit neuronalen Sprach- und Codec-Schichten kombiniert.

| Kategorie | Primitive & Blöcke |
| :--- | :--- |
| **Spektral- & Waveform-DSP** | `stft` / `istft`, Slaney- & HTK-`LogMelFrontend`, `MfccFrontend` (+ $\Delta$/$\Delta\Delta$), `GriffinLimVocoder`, Kaiser-`SincResampler`, `MuLawCodec`, `SpecAugmentTransform` |
| **Alignment & Sprachmodelle** | `rnnt_loss_fwd_bwd` (gestützt auf `log_semiring_dp_scan`), `ConformerBlock`, `RnntTransducerModel` |
| **Neuronale Audio-Codecs** | `ResidualVectorQuantizer` (RVQ), `FsqQuantizer` (FSQ) |

@tab [3d] 3D / 3DGS / NeRF (synop-3d)
Differenzierbares Neural Rendering, Punktwolkenverarbeitung und spärliche LiDAR-Faltungen mit strikt auf `F32` fixierten Raumkoordinaten unter `GATE-07`.

| Domäne | Kern-Structs & Kernel |
| :--- | :--- |
| **3D Gaussian Splatting** | `GaussianSplat3dScene`, differenzierbare EWA-Splat-Projektion + Tile-Rasterizer (Fwd/Bwd) |
| **Instant-NGP NeRF** | `InstantNgpNerfModel`, Multi-Resolution-`HashGrid`, `nerf_volume_render_fwd` / `nerf_volume_render_bwd` |
| **Punktwolken** | `PointNet2SetAbstraction` auf Basis von `synop-tensor::sparse_spatial` (`ball_query`, `farthest_point_sampling`, `knn_search`, `radius_search`) |
| **Spärliche 3D-Voxel** | `VoxelRulebook`, `SubmanifoldSparseConv3d` für LiDAR-Perzeption |
:::

---

## 5. Detailreferenz

:::details 26 Quantisierungsformate, 33 ScalarDTypes & FP8-Tabelle
### 33 byte-adressierbare `ScalarDType`s (1-Byte NonZero-Niche-Enum)

| Gruppe | Konkrete Varianten | Bytebreite | Hauptanwendung |
| :--- | :--- | :---: | :--- |
| **Standard- & erweiterte Floats** | `F16`, `BF16`, `TF32`, `F32`, `F64`, `F128` | 2, 2, 4, 4, 8, 16 | `BF16` für LLM-Gewichte/-Aktivierungen; `F32` für Master-Gewichte, Akkumulatoren & `GATE-07`-3D-Koordinaten; `F64`/`F128` für steife ODEs/PDEs. |
| **Komplexe Zahlen** | `C32`, `C64`, `C128`, `C256` | 4, 8, 16, 32 | `SpectralConv1d`/`2d`, FFT/STFT-Audio-Frontends, `Fno2dBlock`. |
| **9× FP8-Formate** | `F8E4M3FN`, `F8E5M2`, `F8E4M3FNUZ`, `F8E5M2FNUZ`, `F8E8M0FNU`, `F8E5M3FNU`, `F8E3M4`, `F8E4M3`, `F8E4M3B11FNUZ` | 1 | Hopper/Blackwell/MI300 FP8 Tensor Cores, Delayed-Amax-Skalierung, OCP-MX-Block-Exponenten. |
| **Boolean & Ganzzahlen** | `Bool`, `U8`, `I8`, `U16`, `I16`, `U32`, `I32`, `U64`, `I64`, `U128`, `I128` | 1–16 | Masken, Token-IDs, CSR/COO-Indizes, Philox-Zähler, quantisierte Payloads. |
| **Affin quantisierte Ints** | `QInt8`, `QUInt8`, `QInt32` | 1, 1, 4 | Per-Tensor/Per-Channel-INT8-Inferenz und INT32-Akkumulator-Staging. |
| **Sub-Byte & gepackt** *(über `StorageFormat`)* | `PackedSubByte(FP4_E2M1FN)` (`fp4_e2m1_x2`), `BlockQuantized(Mxfp4E2M1 / Nvfp4E2M1)`, `BitPacked1`, `CustomQuant(CustomQuantId)` (`0x8000..=0xFFFF`) | 0.5B / 1 Bit | Blackwell NVFP4/MXFP4 (2 Elem/Byte), 64-Bit-`BitPackedWord`-SNN-Spiketrains (8B pro 64 Spikes) und Out-of-Tree-Formate. |

### 26 First-Class-`QuantScheme`s & Speicherbedarf

| Familie | Schemata (`QuantScheme`) | Blockgeometrie (`elems → bytes`) | Effektive bpw | 7B RAM | 70B RAM |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **GGUF Inline (13)** | `GgufQ4_0`, `GgufQ4_1`, `GgufQ8_0`, `GgufQ4_K`, `GgufQ5_K`, `GgufQ6_K`, `GgufQ2_K`, `GgufQ3_K`, `GgufIq1S`, `GgufIq2Xxs`, `GgufIq3Xxs`, `GgufIq4Nl`, `GgufIq4Xs` | `Q4_0`: 32 → 18B (`F16`-Skala)<br>`Q4_K`: 256 → 144B (`F16`+6b)<br>`Q6_K`: 256 → 210B<br>`Q8_0`: 32 → 34B (`F16`-Skala) | `Q4_0`: 4.50<br>`Q4_K`: 4.50<br>`Q6_K`: 6.56<br>`Q8_0`: 8.50 | 3.94 GB<br>3.94 GB<br>5.74 GB<br>7.44 GB | 39.4 GB<br>39.4 GB<br>57.4 GB<br>74.4 GB |
| **OCP MX & NVFP4 (6)** | `Mxfp4E2M1`, `Nvfp4E2M1`, `Mxfp6E2M3`, `Mxfp6E3M2`, `Mxfp8E4M3`, `Mxfp8E5M2` | `MXFP4`: 32 → 16B + 1B `E8M0`<br>`NVFP4`: 16 → 8B + 1B `E4M3FN` + `F32`-Skala | `MXFP4`: 4.25<br>`NVFP4`: 4.50<br>`MXFP6`: 6.25 | 3.72 GB<br>3.94 GB<br>5.47 GB | 37.2 GB<br>39.4 GB<br>54.7 GB |
| **Weight-Only & Ternary (7)** | `Nf4`, `AwqInt4`, `GptqInt4`, `BitNet158`, `BnbFp4`, `HqqInt4`, `HqqInt2` | `NF4`: 64 → 32B (2-Stufen-Skala)<br>`AWQ`/`GPTQ`: 128 → 64B + `F16`<br>`BitNet158`: 128 → 32B (ternär) | `NF4`: ~4.13<br>`AWQ/GPTQ`: ~4.25<br>`BitNet158`: ~2.25 | 3.61 GB<br>3.72 GB<br>1.97 GB | 36.1 GB<br>37.2 GB<br>19.7 GB |
:::

:::details 12 fusionierte Optimierer, 4 Autograd-Modi & verteiltes Training (`synop-dist`)
### 4 Differenzierungsmodi (`synop-autograd`)

| Modus | API-Einstiegspunkt | Kostenprofil | Wann einsetzen |
| :--- | :--- | :--- | :--- |
| **1. Reverse-Mode-Tape** | `Tape`, `TrackedTensor`, `GradStore` | $O(1)$-Backward-Pass für skalaren Loss bzgl. $N$ Parametern | Standard-Deep-Learning ($N \gg 1$ Eingaben, 1 skalarer Loss); mit `synop-graph`-Activation-Checkpointing koppeln. |
| **2. Forward-Mode Dual / JVP / HVP** | `DualTensor`, `ForwardDualGuard`, `jvp`, `HvpLinearOperator`, `kth_directional_derivative` | $O(1)$ pro Eingaberichtung; exaktes $H \cdot v$ ohne $N \times N$-Hesse-Matrix | Wenige Eingaben / viele Ausgaben, Newton-CG / Natural Gradients, $k$-te Richtungsableitungen. |
| **3. Impliziter Funktionssatz (IFT)** | `ImplicitIftSolver` | $O(1)$-Speicher unabhängig von Forward-Solver-Iterationen | DEQs, differenzierbare konvexe/QP-Schichten, Fixpunkt-Physiksolver ($f(x^*, \theta) = 0$). |
| **4. Zeitkontinuierliches Neural-ODE-Adjoint** | `NeuralOdeAdjoint`, `pinn_pde_derivatives` | $O(1)$-Speicher über kontinuierliche Zeit $[t_0, t_1]$ | Continuous Normalizing Flows, Flow-Matching-Trajektorien, unregelmäßige Zeitreihen, PINNs. |

### Alle 12 integrierten Optimierer (mit `step_verified(VerifiedGrads<'_>)`)

| Optimierer | Zustand / Param | Kernmechanismus | Ideal für |
| :--- | :---: | :--- | :--- |
| **`Sgd`** | 1× (Momentum) | Heavy-Ball- / Nesterov-Momentum | Vision-CNNs (ResNet/ConvNeXt), RL-Policy-Baselines. |
| **`Adam`** | 2× (`m`, `v`) | Adaptive 1. & 2. Momente (gekoppeltes L2) | Kleine Modelle, schnelles Prototyping, RL-Critics. |
| **`AdamW`** | 2× (`m`, `v`) | Entkoppelter Weight Decay | Universeller Standard für Transformer, Embeddings, Biases, Norms. |
| **`Muon`** | 1× (Momentum) | 5-Schritt-Newton-Schulz-Orthogonalisierung (`muon_newton_schulz_5`) | 2D-Hidden-Matrizen im LLM-/ViT-Pretraining (mit `AdamW` für 1D-Parameter kombinieren). |
| **`Lion`** | 1× (`m`) | Vorzeichenbasiertes Momentum-Update | Large-Batch-Vision/Diffusion; halbiert Optimierer-RAM. |
| **`Lbfgs`** | $2m$-Historie | Quasi-Newton-Krümmung mit begrenztem Speicher | PINNs, implizite Physikschichten, kleine wissenschaftliche Fits. |
| **`Adafactor`** | $O(\sqrt{N})$ faktorisiert | Zeilen-/spaltenfaktorisierte zweite Momente | Speicherbegrenztes Single-GPU-LLM-Fine-Tuning. |
| **`RMSprop`** | 1× (`v`) | EMA quadrierter Gradienten | RNNs, nichtstationäre Online-RL-Value-Heads. |
| **`Adagrad`** | 1× (`v`) | Kumulierte skalierte Gradientenquadrate | Spärliche Embeddings und Empfehlungstabellen. |
| **`Adadelta`** | 2× | Einheitenkonsistente gleitende Fenster-Updates | LR-freie Legacy-Sequenzmodelle. |
| **`RAdam`** | 2× (`m`, `v`) | Varianzkorrigierte Anfangsschritte | Warmup-freie Transformer-Läufe. |
| **`NAdam`** | 2× (`m`, `v`) | Nesterov-Lookahead + Adam | Glatte Tabular-/NLP-Konvergenz. |

### Komponierbare N-D-Parallelität (`synop-dist`)

`synop-dist` lädt `libnccl.so.2` dynamisch (`NcclCollectiveBackend` plus `InProcessCollectiveBackend` für deterministische Tests) und stellt `DeviceMesh` (`init_device_mesh`, `submesh`, `flatten`) sowie `DTensor` (`Placement::Shard(dim)`, `Replicate`, `Partial`) bereit. Jedes Collective hängt einen Flight-Recorder-Ringpuffer und SWAR-NaN-Payload-Checks an.

| Strategie | SynOP-Primitiv | Was wird geshardet? | Kommunikationsmuster | Wann wählen |
| :--- | :--- | :--- | :--- | :--- |
| **FSDP2 (1D)** | `fully_shard` / `FullyShardedModel` | Gewichte, Gradienten, Optimiererzustände | 3-spuriges überlapptes AllGather + ReduceScatter | Standard für 7B–70B-Modelle, wenn 1 Schicht auf 1 GPU passt. |
| **HSDP (2D)** | `fully_shard` auf `("replicate", "shard")` | Sharded intra-node, repliziert inter-node | NVLink AG/RS + periodisches Inter-Node-AllReduce | Multi-Node-Cluster mit langsamerem IB/Ethernet als NVLink. |
| **Tensor Parallel (TP)** | `ColwiseParallelLinear`, `RowwiseParallelLinear`, `TensorParallelMlp` | Hidden-Dimension von Matmuls | 2× AllReduce pro Schicht | Einzelne Schicht/KV übersteigt 1 GPU oder latenzarmes NVLink-Decoding. |
| **Sequence Parallel (SP)** | Mit TP auf Norm/Dropout kombiniert | Sequenzdimension außerhalb von TP-Matmuls | ReduceScatter + AllGather | Im Training immer mit TP paaren, um replizierte Aktivierungen zu sparen. |
| **Context Parallel (CP)** | `RingAttentionCp`, `UlyssesAllToAllCp`, `MagiSparseCpEngine` | Sequenzdimension über Attention | Ring-KV-P2P / Head-to-Seq-AllToAll / spärliche Clips | Langkontext-Training (`32k–1M+` Tokens). |
| **Expert Parallel (EP)** | `MoEAllToAllDispatcher`, `LatentMoEAllToAllDispatcher` | MoE-Experten über Ranks | Token-AllToAll-Dispatch/Combine | Spärliche MoEs (DeepSeek V3/V4, Mixtral, Qwen3-MoE, 64–256 Experten). |
| **Pipeline Parallel (PP)** | `PipelineSchedule1F1B` | Schichten über Knoten | P2P-Aktivierungs-/Gradienten-Send/Recv | 100B+-Modelle über viele Knoten mit Micro-Batching. |

```python
import synop
from synop import dist

# 2-rank in-process mesh (swap for NCCL across GPUs with identical API)
mesh = dist.DeviceMesh.in_process([2], ["tp"])
global_w = synop.Tensor.from_list([float(i) for i in range(16)], [4, 4])

# Shard row-wise across "tp" -> each rank owns a [2, 4] local shard
sharded = dist.distribute_tensor(mesh, global_w, [dist.Placement.shard(0)])
assert sharded.global_shape == [4, 4]
assert [s.shape for s in sharded.local_shards()] == [[2, 4], [2, 4]]
```
:::

:::details Attention-Kernel, Scans, lineare Algebra, Sparse & I/O (`synop-compute`, `synop-tensor`, `synop-io`)
### Attention-Kernel-Katalog (`synop-compute`)

| Kernel-Einstiegspunkt | Ideal für | Mechanik |
| :--- | :--- | :--- |
| `flash_attn_dispatch` | Training & Prefill | Wählt automatisch FA1/FA2-Tiled, FA3-Hopper-`wgmma` (`flash_attn_fa3_hopper_wgmma_bf16`) oder FA4-Blackwell-`tcgen05` (`flash_attn_fa4_blackwell_tcgen05_bf16`) über `resolve_flash_attention_version`. |
| `flash_attn_varlen` | Gepackte Ragged Batches | Padding-freie Attention variabler Länge über kumulative `cu_seqlens`-Offsets. |
| `paged_attention_splitk` | Langkontext-Decode | Teilt lange KV-Sequenzen über Threadblocks auf nicht-zusammenhängenden physischen Pages auf. |
| `absorbed_mla_paged_attention` | DeepSeek V2/V3/V4 MLA | Absorbiert $W_{UK}$/$W_{UV}$ in Q/O und rechnet direkt auf komprimierten latenten $c_{KV}$-Pages (4–16× weniger KV-RAM). |
| `block_diffusion_attn_fwd` | LLaDA / TiDAR / DFlash | Ein-Pass-Kausal-Präfix- + bidirektionale Blockmasken (`BlockDiffMaskTag`). |
| `msa2_shared_kv_sparse_attn_fwd` | Ultralanger spärlicher Kontext | Zweistufige Top-$k$-Blockauswahl (`msa2_exp_free_block_score_topk`) über geteilte komprimierte KV-Pages. |
| `cascade_merge_lse` | Prefix-Caching & Ring-CP | Exakte Log-Sum-Exp-(`LSE`)-Zusammenführung über gemeinsamen Präfix + Suffix oder verteilte Chunks. |

- **Quantisierte GEMM & Kernprimitive**: `cuda_fp8_tensorcore_gemm_raw`, `cuda_nvfp4_tensorcore_gemm_raw`, `quant_matmul` (alle 26 `QuantScheme`s), `quantized_linear_q4_0`, `rmsnorm`, `layernorm`, `groupnorm`, `rope`, `partial_rope_fwd`, `swiglu`, `geglu`, `softmax`, `log_softmax`, `sum_dim`, `mean_dim`, `argmax_dim`, `cat_dim`, `stack_dim`, `permute_nd`, `where_select`.
- **Zeitliche & Sequenz-Scans**: Sequenziell fusionierter `ssm_scan`/`ssm_scan_bwd` (Binomial Revolve $O(\log T)$-Checkpointing), arbeitseffizienter `parallel_associative_scan` (Mamba-2 SSD, Gated DeltaNet, RWKV-7, `linear_attention_recurrence`, `ttt_linear_inner_step`) sowie `log_semiring_dp_scan` (CTC, RNN-T, CRF).

### Lineare Algebra & Sparse-Formate (`synop-tensor`)

- **Dichtes BLAS & Solver**: `einsum` (`EinsumSpec`), FP8/MX-`scaled_mm`, MoE-`grouped_mm`, gebatchte `ExactDecompositionEngine`, `KrylovIterativeSolver` und `RandomizedSpectralEngine` (CPU & `cuSOLVER`: Cholesky, SVD, `eigh`, LU/QR/Dreiecks-`solve`, `expm`, `muon_newton_schulz_5`).
- **Räumliche Indizierung (`synop-tensor::sparse_spatial`)**: `knn_search`, `ball_query`, `radius_search`, `farthest_point_sampling`.

| Format | Struct | Idealer Workload | Kernoperationen |
| :--- | :--- | :--- | :--- |
| **CSR** | `CsrMatrix` | Zeilengegliedertes SpMV/SpMM, GNN-Message-Passing | `SpMM`, `scatter_reduce`, `scatter_softmax` (CPU & GPU) |
| **CSC** | `CscMatrix` | Spaltenorientierte Sparse-Solver & CSR-Transpositionen | Spalten-Gather, Sparse-LU-/Cholesky-Faktoren |
| **COO** | `CooMatrix` | Inkrementeller Graphaufbau & Kantenlisten-Import | Schnelles Sortieren/Koaleszieren nach CSR/CSC, `SDDMM` |
| **BSR** | `BsrMatrix` | Block-spärliche Attention & 2:4- / 16×16-Pruning | Block-gekacheltes `SpMM` & `SDDMM` |

### Zero-Pickle-Checkpoints & DataLoader (`synop-io`)

Pickle (`.pt`/`.pth`) führt beim Laden beliebigen Python-Bytecode aus und ist verboten. `synop-io` liest ausschließlich bereichsgeprüfte Binärformate über Zero-Copy-`MmapFile`:
- **Safetensors v1** (`load_safetensors`, `save_safetensors`, `serialize_safetensors_with_metadata`): Exakte Byte-Offset-Prüfung und optionale Endlichkeitstests.
- **GGUF v3** (`GgufFile`, `GgufWriter`): Direkter Mmap-Zugriff für `F32`, `F16`, `BF16`, `Q4_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0` und `IQ2_XXS` ohne vorab erzeugte Dequantisierungskopien.
- **Deadlock-freier DataLoader** (`ParallelDataLoader` / `BatchPrefetchIter`): Deterministisches Epochen-Shuffling (`SamplerKind`), begrenzte lockfreie Prefetch-Queue und saubere Drop-Semantik bei vorzeitigem Abbruch oder `Ctrl-C`.
:::

:::details 13-Zeilen-OS-PAL & 6 Beschleuniger-Backends (`synop-hal`)
### 13-Zeilen-Plattform-OS-PAL (`synop-hal::pal`)

| PAL-Zeile | Abstraktion | Linux- / macOS- / Windows-Garantien |
| :--- | :--- | :--- |
| **1–2. VM & `mmap`** | `OsPal::vm_reserve` / `mmap_readonly` | Seitenausgerichtetes Reserve/Commit und schreibgeschütztes Zero-Copy-Gewichts-Mapping. |
| **3. Huge Pages / THP** | `HugePagePolicy`, `THP_THRESHOLD_BYTES` | Empfiehlt THP (`MADV_HUGEPAGE` / Large Pages) gegen TLB-Misses. |
| **4. W^X-JIT-Pages** | `WxCodeBuffer` | Alloziert `RW`, schreibt Code, leert I-Cache, schaltet auf `RX` um (niemals `RWX`). |
| **5. Affinität & NUMA** | `NumaNodeId`, `NumaSlabAllocator` | Pinnt Worker-Threads und Slabs auf lokale NUMA-Sockets. |
| **6. Treiberlader** | `DynamicLib`, `DriverProbeSpec`, `LibrarySearchPolicy` | Laufzeit-`dlopen`/`LoadLibraryW` mit bereinigten Pfaden; keine Compile-Time-Vendor-Verlinkung. |
| **7. Symbol-Resolver** | `SymbolResolver`, `RawSymbolPtr` | Typsicheres Vtable-Laden für `libcuda`, `libcublasLt`, `libnccl`, `libamdhip64`, `libtpu`. |
| **8. Fork-Sicherheit** | `ForkEpochStamp` (`ForkGuard`) | Verfolgt PID + Fork-Generation für schnellen Abbruch nach POSIX-`fork()`. |
| **9. Monotone Uhren** | `monotonic_now_ns` | Monotone Nanosekunden-Uhr für SLA-Tracking und Profiling. |
| **10. IPC-Handles** | `OsPal`-IPC-Primitive | Prozessübergreifende CUDA-/Vulkan-/SHM-Handle-Übergabe für disaggregiertes Serving & Collectives. |
| **11. Pfadsicherheit** | `PathNormalizer` | Blockiert `..`-Traversal, Symlink-Ausbrüche und absolute Überschreibungen (ZIP-Slip-Firewall). |
| **12–13. Probes** | `IsaCapabilityProbe`, `OsPal`-Env-Guards | Sichere CPUID-/sysctl-Feature-Erkennung und threadsichere Umgebungsabfrage. |

### Parallel-CPU- & Beschleunigerprofile (`synop-hal::cpu`, `synop-hal::accel`)

- **Parallel-CPU (ohne OpenMP)**: `CpuWorkStealingPool` (Chase-Lev-`WorkStealingDeque`), `IsaCapabilityProbe` + `SimdKernelVTable` (AVX2+FMA+F16C, AVX-512, ARM NEON, Scalar, BLIS 6×16 `blis_gemm_f32`), RAII-MXCSR-`DenormalGuard` und `NumaSlabAllocator`.
- **Geräteübergreifende Synchronisation**: 24-Byte-POD-`HalEventToken` ohne Padding `(device, stream_id, stream_gen, event_id, flags)` übergibt Puffer ohne Mutexe zwischen CUDA-, Metal- und CPU-Streams.

| Backend | Hardware-Abdeckung | Kernfähigkeiten |
| :--- | :--- | :--- |
| **NVIDIA CUDA** | `SM70`..`SM121` (Volta → Blackwell DC `SM100` / WS `SM120`) | Dynamisches `libcuda`/`libnvrtc`/`libcublasLt`/`libcufft`; Hopper-`wgmma` & Blackwell-`tcgen05`+TMEM (`GpuArchProfile`); Private-Pool-`CudaGraphService`; `CudaVmmService`; `CudaGreenContextCarveout`. |
| **AMD ROCm / HIP** | CDNA2/3 (MI250/MI300), RDNA3/4 | Dynamisches `libamdhip64` + `libhiprtc` (`HiprtcCompiler`), natives FNUZ-FP8. |
| **Apple Metal** | M1/M2/M3/M4 Apple Silicon | 4-stufige UMA-Zero-Copy-Host/GPU-Puffer, 3-stufiger AOT-Metallib-Cache, `MTLSharedEvent`. |
| **Vulkan 1.3** | Desktop, Android, Embedded-GPUs | SPIR-V-Compute-Shader, Storage-Buffer, `VkFence` & Timeline Semaphores. |
| **Google TPU (`PJRT`)** | Cloud TPU v4/v5e/v5p/v6e | Direkte OpenXLA-PJRT-C-API (`libtpu.so` / `PJRT_PLUGIN_PATH`, `PjrtProgram`). |
| **Edge-NPU & OOT** | Eigene NPUs, neuromorphe Chips | Offene `HalDeviceRegistry` (`DeviceKind::OOT_BASE`) für Out-of-Tree-Geräte. |
:::

:::details Schnelle Verifikations-Checkliste (Fundament → Schicht 3)
Führen Sie diese CPU-isolierten Befehle nach Änderungen an Dtypes, Kerneln, Autograd oder Domänen-Crates aus:

```bash
# 1. Verify SSOT 6-language OpSchema codegen & no_std dtype invariants
CUDA_VISIBLE_DEVICES= cargo run -p synop-xtask -- codegen --check
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-opschema

# 2. Verify HAL PAL, compute kernels, graph JIT/SYNPAOT3, and autograd/NN
CUDA_VISIBLE_DEVICES= cargo test -p synop-hal -p synop-compute -p synop-graph -p synop-autograd -p synop-nn

# 3. Verify Python E2E parity for Layers 0–3
CUDA_VISIBLE_DEVICES= .venv/bin/pytest -q tests/python/test_foundation.py tests/python/test_hal.py \
  tests/python/test_layer1.py tests/python/test_layer2.py tests/python/test_layer3.py
```
:::

---

**Weiter**: Lesen Sie [04 — Modelle & Hochdurchsatz-Serving](04-models-and-serving.md), um Schicht-3-Blöcke zu 31+ Modellarchitekturen zusammenzusetzen und Continuous Batching, Paged-KV-Caches, Prefix-Radix-Bäume und spekulatives Decoding einzusetzen.
