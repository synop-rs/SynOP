# Guardia de compatibilidad de DType para hardware, CUDA y NCCL y negociación en clústeres heterogéneos

:::tldr
- **Problema que resuelve** | Incluso con el mismo código de modelo, el soporte de `BF16`, `FP8`, `NVFP4` y `FP64` varía según la generación de GPU (Volta, Ampere, Ada, Hopper, Blackwell, ROCm, Metal), la versión del toolkit CUDA, la versión de NCCL y la mezcla de nodos en un clúster heterogéneo, provocando `CUDA_ERROR_INVALID_PTX`, `ncclInvalidArgument` o corrupción numérica silenciosa.
- **Diseño unificado** | Sobre `GpuArchProfile` y `RuntimeSystemProfile` (arquitectura SM, versiones de CUDA y NCCL) en la capa HAL, se sitúa `DTypeCompatibilityResolver`, que valida por separado el DType de cómputo (`resolved_compute`) y el DType de transporte colectivo (`resolved_collective_wire`). En clústeres heterogéneos, `negotiate_cluster_dtype()` calcula el máximo común divisor de DType entre todos los rangos e identifica el rango cuello de botella.
- **Soporte de ejecución y políticas** | Permite elegir entre `DTypeFallbackPolicy::AutoFallback` (degradación segura con recomendación de `GradScaler` e informe de diagnóstico) y `StrictError` (bloqueo inmediato antes de invocar el kernel o NCCL), con ejecución extremo a extremo de `BF16`/`FP16` en `tensor_core_cpu.rs` y `synop-dist`.
:::

---

## 1. Términos clave previos

- **SM Compute Capability (`sm_XY`)**: Número que identifica la generación del conjunto de instrucciones (ISA) de hardware en GPUs NVIDIA. Por ejemplo: Volta (V100) es `sm_70`, Turing (T4/RTX 20) es `sm_75`, Ampere (A100/RTX 30) es `sm_80`/`sm_86`, Ada Lovelace (RTX 40/6000 Ada) es `sm_89`, Hopper (H100/H200) es `sm_90`, Blackwell centro de datos (B100/B200) es `sm_100` y Blackwell estación de trabajo (RTX 5090/DGX Spark) es `sm_120`.
- **DType de cómputo (`Compute DType`) vs DType de transporte colectivo (`Collective Wire DType`)**: El DType de cómputo es el tipo de dato que usan los kernels de multiplicación de matrices y atención en los Tensor Cores; el DType de transporte colectivo es el que viaja por NVLink/InfiniBand en operaciones `AllReduce`, `AllGather` y `ReduceScatter`. Aunque la GPU soporte cómputo en `FP8`, si la versión de NCCL del host es antigua no es posible usar `FP8` en el transporte colectivo.
- **`GradScaler` (escalado dinámico de pérdida)**: `FP16` tiene un exponente de 5 bits (rango representable $6.1 \times 10^{-5} \sim 6.55 \times 10^4$), por lo que los gradientes pequeños tienden a sufrir *underflow* a cero. Al degradar desde `BF16` (exponente de 8 bits, mismo rango que `FP32`) hacia `FP16`, es necesario activar `GradScaler`, que multiplica la pérdida por una constante grande durante la retropropagación y revierte el factor antes del paso del optimizador para evitar la divergencia del entrenamiento.
- **Clúster heterogéneo (Heterogeneous Cluster)**: Configuración donde un mismo trabajo de entrenamiento distribuido mezcla distintas generaciones de GPU (p. ej., H100 + A100, Ada + Volta) o nodos con diferentes versiones de CUDA/NCCL. Aunque cada rango supere su comprobación individual, la fase de comunicación colectiva falla de inmediato por incompatibilidad de DType entre rangos.

---

## 2. Problemas que ocurren y cómo los resuelve SynOP

En entornos reales multi-GPU y multi-clúster, los conflictos de DType aparecen principalmente en cinco patrones:

1. **Ejecución de `BF16` en Volta/Turing o Apple Silicon antiguo**: `sm_70`/`sm_75` y Apple M1/M2 carecen de instrucciones nativas `BF16` en hardware, lo que genera `CUDA_ERROR_INVALID_PTX` al lanzar el kernel o cae en una lenta emulación por software.
2. **Solicitud de `FP8` en Ampere/CDNA2**: `sm_80` (A100) y AMD MI250 (`gfx90a`) no disponen de Tensor Cores `FP8`.
3. **Hardware compatible con toolkit desactualizado**: Incluso en Ada (`sm_89`) o Hopper (`sm_90`), un CUDA `< 11.8` no puede compilar PTX `FP8`; y en Blackwell (`sm_100`/`sm_120`), un CUDA `< 12.8` no puede ejecutar MMA de escala por bloque `NVFP4`.
4. **Cómputo `FP8` disponible pero `NCCL < 2.24`**: NCCL incorporó soporte nativo para comunicación colectiva `ncclFloat8e4m3`/`ncclFloat8e5m2` a partir de la versión `2.24`. Pasar un tensor FP8 a un NCCL anterior detiene el entrenamiento con `ncclInvalidArgument`.
5. **Desajuste entre rangos de un clúster heterogéneo**: Si el rango 0 (H100) degrada localmente a `FP8` y el rango 1 (A100) a `BF16`, las longitudes en bytes de `AllGather`/`AllReduce` dejan de coincidir, provocando interbloqueo (*deadlock*) o corrupción de memoria.

SynOP bloquea estos fallos mediante una **guardia previa de 3 niveles** justo antes de ejecutar los kernels:
1. `GpuArchProfile` en la capa HAL (`crates/synop-hal/src/core/types.rs`) identifica con precisión las capacidades de hardware SM/ROCm/Metal/CPU.
2. `RuntimeSystemProfile` combina `GpuArchProfile` con las versiones reales de `toolkit_version` (CUDA/ROCm) y `nccl_version` (`NcclApiVTable::version_tuple()`) del host.
3. `DTypeCompatibilityResolver` (`crates/synop-dist/src/dtype_compat.rs`) evalúa de forma separada el **DType de cómputo y el de transporte colectivo** para un solo rango (`resolve_rank`, `resolve_nvfp4`) o para todo el clúster (`negotiate_cluster_dtype`), resolviendo de manera segura bajo la política `AutoFallback` o `StrictError`.

---

## 3. Arquitectura principal

:::cards
- **RuntimeSystemProfile** | Encapsula `GpuArchProfile` (SM, ROCm, Metal, CPU), `toolkit_version` (CUDA/ROCm) y `nccl_version` en una única huella inmutable
- **Evaluación separada de cómputo y comunicación (`resolve_rank`)** | Valida de forma independiente `resolved_compute` y `resolved_collective_wire` para permitir `FP8` en cómputo y `BF16` en transporte cuando `NCCL < 2.24`
- **Negociación de clúster heterogéneo (`negotiate_cluster_dtype`)** | Recorre todos los perfiles de rango, calcula el DType común máximo del clúster y devuelve `bottleneck_rank` junto con `DTypeConflictReason` en el informe de diagnóstico
- **Kernels de reorganización de memoria agnósticos al DType** | `permute_nd`, `slice_dim`, `cat_dim` e `index_select` en `tensor_core_cpu.rs`, junto con los búferes de comunicación de `synop-dist`, operan dinámicamente sobre `elem_bytes` e `input.dtype()` para garantizar el paso de `BF16`/`FP16`
:::

```mermaid
flowchart TD
    REQ["DType solicitado (BF16 / FP8 / NVFP4 / FP64)"]:::copper
    PROF["RuntimeSystemProfile (GpuArchProfile + CUDA + NCCL)"]:::copper
    COMP{"¿Hardware + toolkit soportan cómputo?"}:::teal
    WIRE{"¿NCCL/colectivo soporta transporte?"}:::teal
    POL1{"Política de Fallback"}:::slate
    FB1["Fallback seguro (BF16→F16+GradScaler / FP8→BF16 / F64→F32)"]:::teal
    ERR["Error inmediato antes de lanzar el kernel"]:::slate
    OK["Confirmado (resolved_compute == resolved_wire)"]:::copper
    SPLIT["Confirmación separada (cómputo FP8 / transporte BF16)"]:::copper
    CLUST["negotiate_cluster_dtype en clúster heterogéneo (común máximo + bottleneck_rank)"]:::copper

    REQ --> PROF
    PROF --> COMP
    COMP -- "Soportado" --> WIRE
    COMP -- "No soportado" --> POL1
    POL1 -- "AutoFallback" --> FB1
    POL1 -- "StrictError" --> ERR
    WIRE -- "Soportado" --> OK
    WIRE -- "NCCL < 2.24" --> SPLIT
    FB1 --> CLUST
    OK --> CLUST
    SPLIT --> CLUST
```

---

## 4. Diferencia frente a enfoques tradicionales

:::compare
- **Frameworks convencionales (fallo implícito)** | Especifican `dtype=torch.float8_e4m3fn` o `bfloat16` y fallan tardíamente en tiempo de lanzamiento del kernel o de llamada a NCCL con `CUDA_ERROR_INVALID_PTX` o `ncclInvalidArgument`. En clústeres heterogéneos, la degradación unilateral por rango arriesga bloqueos en la comunicación.
- **SynOP `DTypeCompatibilityResolver`** | Cruza `GpuArchProfile × CUDA × NCCL` antes de ejecutar kernels o comunicaciones para fijar por separado cómputo y transporte. En una degradación `BF16→F16`, expone `recommend_grad_scaler=true` y `bottleneck_rank` en un informe estructurado.
:::

---

## 5. Flujo de ejecución

:::steps
1. **Recolección del perfil del sistema por rango**: En cada rango se crea un `RuntimeSystemProfile` a partir de `DeviceCapabilitiesSummary`, la versión del toolkit CUDA/ROCm y la tupla de versión obtenida con `NcclApiVTable::probe_and_load()`.
2. **Invocación para rango individual o negociación de clúster**: En un nodo único se llama a `DTypeCompatibilityResolver::resolve_rank(&profile, requested, policy)`. En entornos multi-GPU o multi-nodo heterogéneos se llama a `negotiate_cluster_dtype(&profiles, requested, policy)` sobre el arreglo de perfiles reunido mediante `TcpStore`.
3. **Aplicación de política e integración de `GradScaler`**: Si `StrictError` detecta una incompatibilidad, detiene la ejecución antes de iniciar el entrenamiento. Con `AutoFallback`, configura la precisión de cómputo del modelo usando `report.resolved_compute`, la precisión de los búferes colectivos de `FSDP2`/`Ring`/`AllToAll` usando `report.resolved_collective_wire` y activa el escalador de pérdida cuando `report.recommend_grad_scaler == true`.
4. **Conceptos relacionados**: El detalle a nivel de bits de los formatos de cuantización (FP8, NVFP4, Q4_0) se describe en [Cuantización y determinismo Philox](quantization-and-philox-determinism.html), y la arquitectura de comunicación distribuida 5D/por dominios protegida por esta guardia se aborda en [Paralelismo distribuido, DeviceMesh y FSDP2](distributed-parallelism-and-fsdp2.html).
:::

---

## 6. Limitaciones actuales y precauciones

- **Alcance de verificación en hardware heterogéneo real**: Los 9 escenarios generacionales/heterogéneos de `DTypeCompatibilityResolver` y la ejecución distribuida extremo a extremo de `BF16`/`FP16` están verificados con `InProcessCollectiveBackend` en CPU y la matriz de perfiles de `crates/synop-dist/tests/dtype_compat_and_bf16_suite.rs`. Las pruebas reales con NCCL sobre GPUs físicamente heterogéneas (p. ej., un nodo con H100 + A100 simultáneas) requieren validación adicional en dicho hardware.
- **Modo de ejecución `BF16`/`FP16` en kernels CPU**: Los kernels de reorganización de memoria de `synop-compute` (`permute_nd`, `slice_dim`, `cat_dim`, `index_select`) copian de forma nativa cualquier ancho de byte, mientras que `sdpa` y `cascade_merge_lse` acumulan internamente en `F32` en CPU y restauran el `dtype` original. Algunos kernels CPU especializados (`universal_cpu.rs`, `specialized_cpu.rs`, `optim_cpu.rs`) siguen siendo exclusivos de `F32`, por lo que requieren ejecución en GPU o un `cast` explícito.

---

:::details Especificación de implementación (matriz de compatibilidad DType por hardware, toolkit y NCCL)

| Arquitectura / Backend | `FP16` | `BF16` | `FP8 (E4M3/E5M2)` | `NVFP4` | `FP64` | Fallback por defecto y código de diagnóstico |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **NVIDIA Volta (`sm_70`) / Turing (`sm_75`)** | Sí | No | No | No | Sí | `BF16 → F16` (`HardwareLacksBf16`, `recommend_grad_scaler=true`) |
| **NVIDIA Ampere (`sm_80` / `sm_86`)** | Sí | Sí | No | No | Sí | `FP8 → BF16` (`HardwareLacksFp8`) |
| **NVIDIA Ada (`sm_89`) / Hopper (`sm_90`)** | Sí | Sí | Sí (`CUDA ≥ 11.8`) | No | Sí | `CUDA < 11.8`: `CudaVersionTooOldForFp8` / `NCCL < 2.24`: transporte `BF16` (`NcclVersionTooOldForFp8`) |
| **NVIDIA Blackwell (`sm_100` / `sm_120`)** | Sí | Sí | Sí (`CUDA ≥ 11.8`) | Sí (`CUDA ≥ 12.8`) | Sí | `CUDA < 12.8`: `NVFP4 → F8E4M3` (`CudaVersionTooOldForNvfp4`) |
| **AMD ROCm CDNA2 (`MI250`) / CDNA3 (`MI300X`)** | Sí | Sí | Solo CDNA3 | No | Sí | CDNA2 `FP8 → BF16` (`HardwareLacksFp8`) |
| **Apple Metal (M1/M2 vs M3/M4)** | Sí | Solo M3+ | No | No | No | `F64 → F32` (`HardwareLacksFp64`), M1/M2 `BF16 → F16` |
| **CPU SIMD (`x86_64` / `aarch64`)** | Puente | Puente | No | No | Sí | `FP8/NVFP4 → F32` (puente con acumulación interna en F32) |
:::
