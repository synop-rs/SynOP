# Guardia de compatibilidad DType de hardware, CUDA y NCCL

:::tldr
- **Objetivo** | Evitar `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument` y corrupción numérica silenciosa entre generaciones de GPU (`Volta` a `Blackwell`, `ROCm`, `Metal`, `CPU`), versiones de CUDA/NCCL y clústeres heterogéneos.
- **Flujo** | `DeviceCapabilitiesSummary` -> `GpuArchProfile` -> `RuntimeSystemProfile` (`SM` + `CUDA` + `NCCL`) -> `DTypeCompatibilityResolver` (`resolve_rank`, `resolve_nvfp4`, `negotiate_cluster_dtype`) -> `(resolved_compute, resolved_collective_wire)`
- **Garantía** | Separa el DType de cómputo del DType de transporte colectivo (p. ej. cómputo `FP8` + transporte `BF16` en `NCCL < 2.24`), activa `recommend_grad_scaler` en `BF16 -> F16` y negocia el DType común del clúster con `bottleneck_rank`.
:::

---

## 1. Terminología clave

- **DType de cómputo vs DType de transporte colectivo**: una GPU puede calcular en `FP8` mientras `NCCL < 2.24` exige transportar colectivos en `BF16`.
- **Negociación en clústeres heterogéneos**: `negotiate_cluster_dtype()` calcula el mayor DType común seguro entre rangos mixtos (p. ej. `H100 + A100` → `BF16`) e informa `bottleneck_rank`.
- **`DTypeFallbackPolicy`**: `AutoFallback` (respaldo seguro con informe) o `StrictError` (fallo inmediato antes de lanzar kernels).

---

## 2. Arquitectura y flujo de resolución

```mermaid
flowchart TD
    REQ["DType solicitado (BF16 / FP8 / NVFP4 / FP64)"]:::copper --> PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    PROF --> COMP{"¿HW + Toolkit compatible?"}:::teal
    COMP -- "Sí" --> WIRE{"¿Transporte NCCL compatible?"}:::teal
    COMP -- "No" --> FB["AutoFallback (BF16->F16+GradScaler / FP8->BF16) o StrictError"]:::slate
    WIRE -- "Sí" --> OK["Resuelto (cómputo == transporte)"]:::copper
    WIRE -- "NCCL < 2.24" --> SPLIT["Separado (cómputo FP8 / transporte BF16)"]:::copper
    FB & OK & SPLIT --> CLUST["negotiate_cluster_dtype() -> DType común + bottleneck_rank"]:::copper
```

## 3. Restricciones actuales

- Los 9 escenarios de compatibilidad y las rutas distribuidas `BF16`/`FP16` se verifican en `dtype_compat_and_bf16_suite.rs` sobre `InProcessCollectiveBackend`; la validación en nodos GPU físicos heterogéneos requiere hardware dedicado.
