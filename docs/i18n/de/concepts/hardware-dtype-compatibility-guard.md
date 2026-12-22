# Hardware-, CUDA- & NCCL-DType-Kompatibilitätswächter

:::tldr
- **Ziel** | `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument` und stille numerische Fehler über GPU-Generationen (`Volta` bis `Blackwell`, `ROCm`, `Metal`, `CPU`), Toolkit-/NCCL-Versionen und heterogene Cluster hinweg vorab verhindern.
- **Pipeline** | `DeviceCapabilitiesSummary` -> `GpuArchProfile` -> `RuntimeSystemProfile` (`SM` + `CUDA` + `NCCL`) -> `DTypeCompatibilityResolver` (`resolve_rank`, `resolve_nvfp4`, `negotiate_cluster_dtype`) -> `(resolved_compute, resolved_collective_wire)`
- **Garantie** | Trennt Rechen-DType und kollektiven Wire-DType (z. B. `FP8`-Berechnung + `BF16`-Wire bei `NCCL < 2.24`), setzt `recommend_grad_scaler` bei `BF16 -> F16`-Fallback und ermittelt den gemeinsamen Cluster-DType samt `bottleneck_rank`.
:::

---

## 1. Schlüsselbegriffe

- **Compute-DType vs. Collective-Wire-DType**: Ein GPU-Kern kann `FP8` berechnen, während `NCCL < 2.24` auf dem Kommunikationspfad `BF16` erfordert.
- **Heterogene Cluster-Aushandlung**: `negotiate_cluster_dtype()` bestimmt den größten gemeinsamen sicheren DType über gemischte Ränge (z. B. `H100 + A100` → `BF16`) und meldet `bottleneck_rank`.
- **`DTypeFallbackPolicy`**: `AutoFallback` (sicherer Fallback mit Bericht) oder `StrictError` (sofortiger Abbruch vor Kernelstart).

---

## 2. Architektur & Auflösungsfluss

```mermaid
flowchart TD
    REQ["Angeforderter DType (BF16 / FP8 / NVFP4 / FP64)"]:::copper --> PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    PROF --> COMP{"HW + Toolkit unterstützt?"}:::teal
    COMP -- "Ja" --> WIRE{"NCCL-Wire unterstützt?"}:::teal
    COMP -- "Nein" --> FB["AutoFallback (BF16->F16+GradScaler / FP8->BF16) oder StrictError"]:::slate
    WIRE -- "Ja" --> OK["Aufgelöst (Compute == Wire)"]:::copper
    WIRE -- "NCCL < 2.24" --> SPLIT["Getrennt (Compute FP8 / Wire BF16)"]:::copper
    FB & OK & SPLIT --> CLUST["negotiate_cluster_dtype() -> Cluster-DType + bottleneck_rank"]:::copper
```

## 3. Aktuelle Einschränkungen

- Alle 9 Hardware-/Cluster-Szenarien sowie `BF16`/`FP16`-End-to-End-Pfade sind in `dtype_compat_and_bf16_suite.rs` auf `InProcessCollectiveBackend` verifiziert; reale heterogene GPU-Knoten erfordern entsprechende physische Hardware.
