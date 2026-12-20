# `Tape` dinámico vs. `IrGraph` SSA estático

:::tldr
- **Objetivo** | Comparar la ejecución dinámica en modo inverso `Tape`/VJP en `synop-autograd` frente a la ejecución compilada del grafo SSA estático `IrGraph` en `synop-graph`.
- **Pipeline** | `GraphTracer` -> `IrGraph` -> `dce_pass` -> `cse_pass` -> `fusion_pass` -> `MemoryPlanner` -> `GraphExecutor` (`capture_cuda_graph` / `replay_cuda_graph`)
- **Garantía** | `#![forbid(unsafe_code)]` en todo `synop-graph`, reutilización estática de ranuras *best-fit* voraz sin asignaciones por paso y reproducción `CUgraphExec` en un único lanzamiento.
:::

---

## 1. Dos modelos de ejecución en SynOP

La autodiferenciación dinámica en modo inverso registra las operaciones a medida que se ejecutan, lo que facilita la depuración estilo Python y el flujo de control arbitrario. Los grafos estáticos compilados congelan el cómputo en un DAG SSA respaldado por un *arena* antes de ejecutar pases de optimización, planificación de memoria y fusión de kernels.

SynOP mantiene ambos motores como capas de primera clase. Usa `Tape` al prototipar flujos de control irregulares y luego compila los bucles de entrenamiento o inferencia en estado estable en `IrGraph` y `GraphExecutor`.

:::cards
@card [EAGER] `Tape` &amp; `TrackedTensor` (`synop-autograd`)
Registra entradas `TapeNode` dinámicamente durante el paso *forward* y las recorre en orden inverso mediante `backward_from_loss()` o `backward()` para poblar `GradStore`. Admite ramificación dinámica y VJPs implícitos (`implicit_vjp`) sin paso de compilación.

@card [STATIC IR] `IrGraph` (`synop-graph/src/ir.rs`)
Almacena un *arena* denso de entradas `ValueId`, `NodeId`, `ValueMeta` e `IrOp` con grupos de checkpoint y épocas de rematerialización. Se construye directamente con `GraphBuilder` o se captura mediante `GraphTracer` y `TracedTensor`.

@card [PASSES] Pipeline del compilador (`passes.rs`)
`optimize_graph` ejecuta `DCE -> CSE -> Fusion -> DCE` (`dce_pass`, `cse_pass`, `fusion_pass`). `optimize_graph_general` sustituye el pase por `general_fusion_pass` usando `FusionPolicy` para emitir subgrafos `FusedRegionIr`.

@card [RUNTIME] `GraphExecutor` (`executor.rs`)
Ejecuta `MemoryPlanner::plan` una sola vez en `compile()` o `compile_jit()` para preasignar `input_buffers`, `slot_buffers` y `output_buffers`. Opcionalmente incrusta `InGraphAdamWState` y reproduce el paso completo mediante `capture_cuda_graph()` y `replay_cuda_graph()`.
:::

```mermaid
flowchart TD
    subgraph EAGER["Modo inverso dinámico (synop-autograd)"]
        FWD["Ejecución de op forward<br/>TrackedTensor"]:::copper
        TAPE["Tape (Vec&lt;TapeNode&gt;)<br/>Registrado en cada paso"]:::copper
        BWD["backward_from_loss() / backward()<br/>Recorrido VJP en GradStore"]:::copper
    end

    subgraph STATIC["Grafo SSA estático compilado (synop-graph)"]
        TR["GraphBuilder / GraphTracer<br/>IrGraph (ValueId + NodeId + IrOp)"]:::teal
        AD["Autodiferenciación de grafo estático<br/>build_ce_backward_graph() / build_mse_backward_graph()"]:::teal
        OPT["optimize_graph()<br/>DCE -&gt; CSE -&gt; Fusion -&gt; DCE"]:::teal
        MEM["MemoryPlanner::plan()<br/>Ranuras best-fit de barrido lineal"]:::teal
        EXEC["GraphExecutor<br/>Búferes preasignados + CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph()"| EXEC
```

---

## 2. `Tape` dinámico vs. `IrGraph` compilado

Un `Tape` dinámico (*eager*) paga sobrecarga de despacho, asignación y lanzamiento en cada operación de cada paso. Como el motor no puede inspeccionar nodos futuros antes de ejecutar el actual, no puede fusionar `Add + RmsNorm` ni reciclar búferes intermedios estáticamente.

Un `IrGraph` estático observa todo el DAG por adelantado. Elimina nodos muertos, deduplica expresiones puras, fusiona secuencias limitadas por memoria en kernels únicos y empaqueta tensores intermedios en ranuras reutilizables antes de que comience el primer paso.

:::compare
@col bad `Tape` dinámico en modo inverso (Eager)
- Asigna registros `TapeNode` y búferes intermedios en cada paso *forward*.
- Despacha cada kernel de forma individual desde el host, exponiendo la latencia de lanzamiento en tensores pequeños.
- No puede demostrar la vida útil entre operaciones de forma global, por lo que el pico de memoria de activación queda cerca de la suma de los tensores guardados.
- Reinterpreta la misma secuencia de ops en cada iteración sin fusión ni reproducción de grafo.

@col good `IrGraph` SSA estático + `GraphExecutor`
- Ejecuta `dce_pass` (DFS inverso desde `graph.outputs`), `cse_pass` con alcance por época y `fusion_pass` (`FusedAddRmsNorm`, `FusedBiasAct`).
- Calcula intervalos `[def_step, last_use_step]` en `MemoryPlanner` para reutilizar búferes `SlotSpec` sin asignaciones por paso.
- Construye grafos *backward* estáticos (`build_ce_backward_graph`, `build_mse_backward_graph`) con rematerialización de checkpoints antes de optimizar.
- Captura *forward*, *backward* y `AdamW` opcional en grafo dentro de un solo `CudaGraphExec` lanzado por `cuGraphLaunch`.
:::

---

## 3. Del trazado a la reproducción de CUDA Graph en un solo lanzamiento

`GraphExecutor::compile()` congela la estructura del grafo y ejecuta `optimize_graph` cuando `optimize` está habilitado. Para cargas en CPU, `compile_jit()` ejecuta `optimize_graph_general` y combina nodos `FusedRegionIr` con verificación `PointsToAliasDb` y emisión JIT nativa `x86_64` AVX2+FMA.

:::steps
#### 1. Capturar o construir el grafo SSA
Registra ops mediante `GraphTracer` y `TracedTensor` o emite nodos `IrOp` directamente con `GraphBuilder`. Las entradas se mapean a `StorageLoc::Input(slot)` y los pesos entrenables a `StorageLoc::Param(param_idx)`.

#### 2. Añadir el paso *backward* estático y épocas de checkpoint
Llama a `build_ce_backward_graph` o `build_mse_backward_graph` para emitir nodos VJP estáticos directamente dentro del mismo `IrGraph`. Las épocas de rematerialización de activaciones intercambian cómputo extra por memoria acotada antes de que corran los pases.

#### 3. Ejecutar los pases DCE, CSE y de fusión
`optimize_graph` ejecuta `dce_pass`, `cse_pass`, `fusion_pass` y un `dce_pass` final. Los pares redundantes `Add + RmsNorm` colapsan en `FusedAddRmsNorm`, y `AddBias + Activation` colapsa en `FusedBiasAct`.

#### 4. Planificar ranuras estáticas de búfer con coloreado por barrido lineal
`MemoryPlanner::plan` fija entradas, parámetros y salidas, y luego rastrea `[def_step, last_use_step]` a través de los nodos de cómputo vivos en orden topológico. Cada intermedio recibe el `SlotSpec` libre más pequeño con igual `ScalarDType` cuyo `slot_free_after < my_def`.

#### 5. Preasignar y capturar opcionalmente un CUDA Graph
`GraphExecutor` asigna `input_buffers`, `slot_buffers` y `output_buffers` una sola vez durante la compilación. Llamar a `enable_in_graph_adamw()` integra las actualizaciones del optimizador dentro del grafo, y `capture_cuda_graph()` graba un único `CudaGraphExec` para llamadas repetidas a `replay_cuda_graph()`.
:::

---

## 4. Referencia de pases del compilador y tipos

:::details Matriz de símbolos principales de `synop-autograd` y `synop-graph`
| Símbolo | Crate / Módulo | Rol / Invariante clave |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` | `synop-autograd/src/tape.rs` | Cinta dinámica en modo inverso que guarda registros `TapeNode`; puebla `GradStore`. |
| `IrGraph` / `GraphBuilder` | `synop-graph/src/ir.rs` | IR SSA en *arena* denso indexado por `ValueId(u32)` y `NodeId(u32)`. |
| `dce_pass` | `synop-graph/src/passes.rs` | Marca nodos no fuente inalcanzables como muertos mediante DFS inverso desde `graph.outputs`. |
| `cse_pass` | `synop-graph/src/passes.rs` | Deduplicación conmutativa por época indexada por `CseKey`. |
| `fusion_pass` | `synop-graph/src/passes.rs` | Reescribe `Add + RmsNorm -> FusedAddRmsNorm` y `AddBias + Act -> FusedBiasAct`. |
| `general_fusion_pass` | `synop-graph/src/fusion.rs` | Fusión de subgrafos DAG guiada por políticas que emite `FusedRegionIr`. |
| `MemoryPlanner::plan` | `synop-graph/src/passes.rs` | Coloreado *best-fit* voraz por barrido lineal que devuelve `naive_intermediate_bytes` vs. `planned_intermediate_bytes`. |
| `GraphExecutor::compile` | `synop-graph/src/executor.rs` | Ejecuta `optimize_graph`, construye `MemoryPlan` y preasigna búferes estáticos una vez. |
| `GraphExecutor::compile_jit` | `synop-graph/src/executor.rs` | Ejecuta `optimize_graph_general`, comprobaciones `PointsToAliasDb` y preparación JIT W^X `x86_64` AVX2+FMA. |
| `capture_cuda_graph` | `synop-graph/src/executor.rs` | Captura la ejecución del stream en `CudaGraphExec` para reproducción con `cuGraphLaunch`. |
| `InGraphAdamWState` | `synop-graph/src/executor.rs` | Mantiene `m_bufs`, `v_bufs` y `step_counter` dentro de `GraphExecutor` para pasos de entrenamiento fusionados. |
:::
