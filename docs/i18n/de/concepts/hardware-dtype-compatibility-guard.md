# Hardware-, CUDA- und NCCL-DType-Kompatibilitätswächter und Aushandlung in heterogenen Clustern

:::tldr
- **Gelöstes Problem** | Selbst bei identischem Modellcode variiert die Unterstützung für `BF16`, `FP8`, `NVFP4` und `FP64` je nach GPU-Generation (Volta, Ampere, Ada, Hopper, Blackwell, ROCm, Metal), CUDA-Toolkit-Version, NCCL-Version und heterogener Cluster-Zusammensetzung. Dies führt zu `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument` oder stiller numerischer Beschädigung.
- **Integriertes Design** | Auf Basis von `GpuArchProfile` + `RuntimeSystemProfile` (SM-Architektur, CUDA- und NCCL-Version) im HAL trennt der `DTypeCompatibilityResolver` die Prüfung von Rechen-DType (`resolved_compute`) und kollektivem Wire-DType (`resolved_collective_wire`). In heterogenen Clustern berechnet `negotiate_cluster_dtype()` den größten gemeinsamen DType aller Ranks samt Engpass-Rank (`bottleneck_rank`).
- **Laufzeit- & Richtlinienunterstützung** | Zur Wahl stehen `DTypeFallbackPolicy::AutoFallback` (sicherer Fallback samt `GradScaler`-Empfehlung und Diagnosebericht) sowie `StrictError` (sofortiges Blockieren vor Kernel- oder NCCL-Aufruf). Durchgehendes End-to-End-`BF16`/`FP16` wird in `tensor_core_cpu.rs` und `synop-dist` unterstützt.
:::

---

## 1. Zentrale Begriffe vorab

- **SM Compute Capability (`sm_XY`)**: Versionsnummer der Hardware-Befehlssatzgeneration (ISA) einer NVIDIA-GPU. Beispielsweise nutzt Volta (V100) `sm_70`, Turing (T4/RTX 20) `sm_75`, Ampere (A100/RTX 30) `sm_80`/`sm_86`, Ada Lovelace (RTX 40/6000 Ada) `sm_89`, Hopper (H100/H200) `sm_90`, Blackwell Rechenzentrum (B100/B200) `sm_100` und Blackwell Workstation (RTX 5090/DGX Spark) `sm_120`.
- **Rechen-DType (`Compute DType`) vs. Kommunikations-Wire-DType (`Collective Wire DType`)**: Der Rechen-DType ist der Datentyp, den Matrixmultiplikations- und Attention-Kernel auf den Tensor Cores verwenden. Der Kommunikations-Wire-DType ist der Datentyp, der bei `AllReduce`, `AllGather` und `ReduceScatter` über NVLink/InfiniBand übertragen wird. Selbst wenn die GPU `FP8`-Berechnungen unterstützt, kann `FP8` auf der Kommunikationsleitung nicht verwendet werden, sofern die NCCL-Version des Hosts zu alt ist.
- **`GradScaler` (Dynamische Verlustskalierung)**: `FP16` besitzt nur einen 5-Bit-Exponenten (Wertebereich $6.1 \times 10^{-5} \sim 6.55 \times 10^4$), weshalb kleine Gradienten leicht zu `0` unterlaufen. Beim Fallback von `BF16` (8-Bit-Exponent, gleicher Wertebereich wie FP32) auf `FP16` muss ein `GradScaler` aktiviert werden, der den Loss vor dem Rückwärtsdurchlauf mit einer großen Konstante skaliert und vor dem Optimizer-Schritt wieder zurückskaliert, um ein Divergieren des Trainings zu verhindern.
- **Heterogener Cluster (Heterogeneous Cluster)**: Ein einzelner verteilter Trainingsjob, der Knoten mit unterschiedlichen GPU-Generationen (z. B. H100 + A100, Ada + Volta) oder abweichenden CUDA-/NCCL-Versionen mischt. Selbst wenn jeder einzelne Rank für sich genommen gültig ist, führt ein DType-Konflikt zwischen den Ranks bei Kollektivoperationen sofort zum Ausfall.

---

## 2. Auftretende Probleme und Lösungsansatz von SynOP

In realen Multi-GPU- und Multi-Cluster-Umgebungen treten DType-Konflikte im Wesentlichen in 5 Mustern auf:

1. **Ausführung von `BF16` auf Volta/Turing oder älterem Apple Silicon**: `sm_70`/`sm_75` sowie Apple M1/M2 besitzen keine nativen Hardware-`BF16`-Befehle, sodass beim Kernel-Start `CUDA_ERROR_INVALID_PTX` auftritt oder auf langsame Software-Emulation zurückgefallen wird.
2. **Anforderung von `FP8` auf Ampere/CDNA2**: `sm_80` (A100) und AMD MI250 (`gfx90a`) verfügen über keine `FP8`-Tensor-Cores.
3. **Hardware unterstützt den Typ, aber die Toolkit-Version ist zu alt**: Selbst auf Ada (`sm_89`) oder Hopper (`sm_90`) lässt sich bei CUDA `< 11.8` kein `FP8`-PTX kompilieren; ebenso erfordert `NVFP4`-Block-Scale-MMA auf Blackwell (`sm_100`/`sm_120`) mindestens CUDA `12.8`.
4. **Berechnung in `FP8` möglich, aber `NCCL < 2.24`**: NCCL unterstützt Kollektivoperationen mit `ncclFloat8e4m3`/`ncclFloat8e5m2` nativ erst ab Version `2.24`. Wird ein FP8-Tensor direkt an eine ältere NCCL-Version übergeben, bricht das Training mit `ncclInvalidArgument` ab.
5. **Rank-Inkonsistenz im heterogenen Cluster**: Fällt Rank 0 (H100) eigenständig auf `FP8` und Rank 1 (A100) auf `BF16` zurück, weichen die Byte-Längen bei `AllGather`/`AllReduce` voneinander ab, was zu Deadlocks oder Speicherbeschädigung führt.

SynOP blockiert diese Fälle direkt vor der Kernel-Ausführung durch einen **dreistufigen Vorab-Wächter**:
1. `GpuArchProfile` in der HAL-Schicht (`crates/synop-hal/src/core/types.rs`) identifiziert exakt die Hardware-Fähigkeiten für SM/ROCm/Metal/CPU.
2. `RuntimeSystemProfile` kombiniert `GpuArchProfile` mit der tatsächlich auf dem Host installierten `toolkit_version` (CUDA/ROCm) und `nccl_version` (`NcclApiVTable::version_tuple()`).
3. `DTypeCompatibilityResolver` (`crates/synop-dist/src/dtype_compat.rs`) prüft für einzelne Ranks (`resolve_rank`, `resolve_nvfp4`) oder den gesamten Cluster (`negotiate_cluster_dtype`) **Rechen-DType und Kommunikations-Wire-DType getrennt** und legt den effektiven Typ gemäß `AutoFallback` oder `StrictError` sicher fest.

---

## 3. Kernarchitektur

:::cards
- **RuntimeSystemProfile** | Kapselt `GpuArchProfile` (SM, ROCm, Metal, CPU) + `toolkit_version` (CUDA/ROCm) + `nccl_version` in einem unveränderlichen Fingerabdruck
- **Getrennte Entscheidung für Rechnen & Kommunikation (`resolve_rank`)** | Validiert Rechen-DType (`resolved_compute`) und kollektiven Wire-DType (`resolved_collective_wire`) unabhängig, sodass selbst mit `NCCL < 2.24` sicher in FP8 gerechnet und in BF16 kommuniziert werden kann
- **Aushandlung im heterogenen Cluster (`negotiate_cluster_dtype`)** | Iteriert über alle Rank-Profile, ermittelt den größten gemeinsamen DType des Clusters und liefert `bottleneck_rank` sowie `DTypeConflictReason` als strukturierten Diagnosebericht
- **DType-agnostische Speicherumordnungs-Kernel** | `permute_nd`, `slice_dim`, `cat_dim` und `index_select` in `tensor_core_cpu.rs` sowie die Kommunikationspuffer von `synop-dist` arbeiten dynamisch über `elem_bytes` bzw. `input.dtype()` und sichern die durchgängige `BF16`/`FP16`-Ausführung
:::

```mermaid
flowchart TD
    REQ["Angeforderter DType (BF16 / FP8 / NVFP4 / FP64)"]:::copper
    PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    COMP{"Hardware + Toolkit unterstützen Berechnung?"}:::teal
    WIRE{"NCCL/Kollektiv-Wire unterstützt?"}:::teal
    POL1{"Fallback-Richtlinie"}:::slate
    FB1["Sicherer Fallback (BF16→F16+GradScaler / FP8→BF16 / F64→F32)"]:::teal
    ERR["Sofortiger Fehlerabbruch vor Kernel-Start"]:::slate
    OK["Bestätigt (resolved_compute == resolved_wire)"]:::copper
    SPLIT["Getrennte Bestätigung (Rechnen FP8 / Wire BF16)"]:::copper
    CLUST["Heterogener Cluster: negotiate_cluster_dtype (größter gemeinsamer Typ + bottleneck_rank)"]:::copper

    REQ --> PROF
    PROF --> COMP
    COMP -- "Unterstützt" --> WIRE
    COMP -- "Nicht unterstützt" --> POL1
    POL1 -- "AutoFallback" --> FB1
    POL1 -- "StrictError" --> ERR
    WIRE -- "Unterstützt" --> OK
    WIRE -- "NCCL < 2.24" --> SPLIT
    FB1 --> CLUST
    OK --> CLUST
    SPLIT --> CLUST
```

---

## 4. Unterschied zu herkömmlichen Ansätzen

:::compare
- **Herkömmliche Frameworks (implizites Scheitern)** | Nach Angabe von `dtype=torch.float8_e4m3fn` oder `bfloat16` erfolgt der Absturz verspätet beim Kernel-Launch oder NCCL-Aufruf mit `CUDA_ERROR_INVALID_PTX` bzw. `ncclInvalidArgument`. In heterogenen Clustern drohen durch eigenständige Rank-Fallbacks Kommunikations-Hangs.
- **SynOP `DTypeCompatibilityResolver`** | Prüft `GpuArchProfile × CUDA × NCCL` bereits vor Kernel- und Kommunikationsstart und entscheidet Rechen- und Wire-DType getrennt. Beim Fallback `BF16→F16` werden `recommend_grad_scaler=true` und `bottleneck_rank` in einem strukturierten Bericht ausgegeben.
:::

---

## 5. Ausführungsablauf

:::steps
1. **Systemprofil je Rank erfassen**: Auf jedem Rank wird aus `DeviceCapabilitiesSummary`, der CUDA/ROCm-Toolkit-Version und dem Versions-Tupel von `NcclApiVTable::probe_and_load()` ein `RuntimeSystemProfile` erstellt.
2. **Einzel-Rank- oder Cluster-Aushandlung aufrufen**: Auf einem Einzelknoten wird `DTypeCompatibilityResolver::resolve_rank(&profile, requested, policy)` aufgerufen; in heterogenen Multi-GPU-/Multi-Node-Setups wird das über `TcpStore` gesammelte Profil-Array an `negotiate_cluster_dtype(&profiles, requested, policy)` übergeben.
3. **Richtlinie anwenden und `GradScaler` koppeln**: Bei `StrictError` bricht ein Konflikt vor Trainingsbeginn sofort ab. Bei `AutoFallback` konfiguriert `report.resolved_compute` die Modellrechenpräzision und `report.resolved_collective_wire` die Kommunikationspuffer für `FSDP2`/`Ring`/`AllToAll`; ist `report.recommend_grad_scaler == true`, wird der Loss-Scaler aktiviert.
4. **Weiterführende Konzeptprimer**: Der Bit-Aufbau der Quantisierungsformate (FP8, NVFP4, Q4_0) wird in [Quantisierung und Philox-Determinismus](quantization-and-philox-determinism.html) erläutert; die von diesem Wächter geschützte 5D-/Domänen-Verteilungskommunikation findet sich in [Verteilte Parallelität, DeviceMesh und FSDP2](distributed-parallelism-and-fsdp2.html).
:::

---

## 6. Aktuelle Einschränkungen und Hinweise

- **Validierungsumfang auf physisch heterogenen GPUs**: Die 9 Generationen- und Cluster-Szenarien des `DTypeCompatibilityResolver` sowie die verteilte End-to-End-Ausführung von `BF16`/`FP16` sind über das CPU-`InProcessCollectiveBackend` und Profil-Matrix-Tests (`crates/synop-dist/tests/dtype_compat_and_bf16_suite.rs`) verifiziert. Echte physische NCCL-Tests auf gemischten Knoten (z. B. H100 + A100 im selben Server) erfordern eine zusätzliche Prüfung auf der Zielhardware.
- **Ausführungsweg von `BF16`/`FP16` in CPU-Kerneln**: Die Speicherumordnungs-Kernel in `synop-compute` (`permute_nd`, `slice_dim`, `cat_dim`, `index_select`) kopieren alle Byte-Breiten nativ; `sdpa` und `cascade_merge_lse` akkumulieren auf der CPU intern in `F32` und konvertieren zurück in den ursprünglichen `dtype`. Einige spezialisierte CPU-Kernel (`universal_cpu.rs`, `specialized_cpu.rs`, `optim_cpu.rs`) sind weiterhin `F32`-exklusiv und benötigen GPU-Ausführung oder einen expliziten `cast`.

---

:::details Implementierungsspezifikation (DType-Kompatibilitätsmatrix nach Hardware, Toolkit und NCCL)

| Architektur / Backend | `FP16` | `BF16` | `FP8 (E4M3/E5M2)` | `NVFP4` | `FP64` | Standard-Fallback & Diagnosecode bei fehlender Unterstützung |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA Volta (`sm_70`) / Turing (`sm_75`)** | O | X | X | X | O | `BF16 → F16` (`HardwareLacksBf16`, `recommend_grad_scaler=true`) |
| **NVIDIA Ampere (`sm_80` / `sm_86`)** | O | O | X | X | O | `FP8 → BF16` (`HardwareLacksFp8`) |
| **NVIDIA Ada (`sm_89`) / Hopper (`sm_90`)** | O | O | O (`CUDA ≥ 11.8`) | X | O | `CUDA < 11.8`: `CudaVersionTooOldForFp8` / `NCCL < 2.24`: Wire `BF16` (`NcclVersionTooOldForFp8`) |
| **NVIDIA Blackwell (`sm_100` / `sm_120`)** | O | O | O (`CUDA ≥ 11.8`) | O (`CUDA ≥ 12.8`) | O | `CUDA < 12.8`: `NVFP4 → F8E4M3` (`CudaVersionTooOldForNvfp4`) |
| **AMD ROCm CDNA2 (`MI250`) / CDNA3 (`MI300X`)** | O | O | Nur CDNA3 | X | O | CDNA2 `FP8 → BF16` (`HardwareLacksFp8`) |
| **Apple Metal (M1/M2 vs. M3/M4)** | O | Nur M3+ | X | X | X | `F64 → F32` (`HardwareLacksFp64`), M1/M2 `BF16 → F16` |
| **CPU SIMD (`x86_64` / `aarch64`)** | Brücke O | Brücke O | X | X | O | `FP8/NVFP4 → F32` (interne F32-Akkumulationsbrücke) |
:::
