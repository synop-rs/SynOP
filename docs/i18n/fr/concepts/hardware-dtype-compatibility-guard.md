# Garde de compatibilité DType matériel, CUDA et NCCL

:::tldr
- **Objectif** | Prévenir `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument` et la corruption numérique silencieuse entre générations GPU (`Volta` à `Blackwell`, `ROCm`, `Metal`, `CPU`), versions CUDA/NCCL et clusters hétérogènes.
- **Pipeline** | `DeviceCapabilitiesSummary` -> `GpuArchProfile` -> `RuntimeSystemProfile` (`SM` + `CUDA` + `NCCL`) -> `DTypeCompatibilityResolver` (`resolve_rank`, `resolve_nvfp4`, `negotiate_cluster_dtype`) -> `(resolved_compute, resolved_collective_wire)`
- **Garantie** | Sépare le DType de calcul du DType de transport collectif (ex. calcul `FP8` + transport `BF16` sur `NCCL < 2.24`), signale `recommend_grad_scaler` lors d'un repli `BF16 -> F16` et négocie le DType commun optimal du cluster avec `bottleneck_rank`.
:::

---

## 1. Terminologie clé

- **DType de calcul vs DType de transport collectif** : un GPU peut exécuter le calcul en `FP8` tandis qu'un `NCCL < 2.24` impose un transport collectif en `BF16`.
- **Négociation de cluster hétérogène** : `negotiate_cluster_dtype()` calcule le plus grand DType commun sûr sur l'ensemble des rangs (ex. `H100 + A100` → `BF16`) et identifie `bottleneck_rank`.
- **`DTypeFallbackPolicy`** : `AutoFallback` (repli sûr avec rapport structuré) ou `StrictError` (arrêt immédiat avant lancement).

---

## 2. Architecture et flux de résolution

```mermaid
flowchart TD
    REQ["DType demandé (BF16 / FP8 / NVFP4 / FP64)"]:::copper --> PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    PROF --> COMP{"Calcul supporté ?"}:::teal
    COMP -- "Oui" --> WIRE{"Transport NCCL supporté ?"}:::teal
    COMP -- "Non" --> FB["AutoFallback (BF16->F16+GradScaler / FP8->BF16) ou StrictError"]:::slate
    WIRE -- "Oui" --> OK["Résolu (calcul == transport)"]:::copper
    WIRE -- "NCCL < 2.24" --> SPLIT["Résolu séparé (calcul FP8 / transport BF16)"]:::copper
    FB & OK & SPLIT --> CLUST["negotiate_cluster_dtype() -> DType commun + bottleneck_rank"]:::copper
```

## 3. Contraintes actuelles

- Les 9 scénarios de compatibilité matérielle et l'exécution distribuée `BF16`/`FP16` sont vérifiés sur `InProcessCollectiveBackend` (`dtype_compat_and_bf16_suite.rs`) ; la validation sur nœuds GPU physiques hétérogènes requiert le matériel correspondant.
