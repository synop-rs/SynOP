# `Tape` de ejecución inmediata vs `IrGraph` SSA estático

:::tldr
- **Problema que resuelve** | La diferenciación automática de ejecución inmediata (*eager*) al estilo PyTorch sobresale en bifurcaciones dinámicas y depuración, pero en cada paso repite la latencia de lanzamiento de kernels, reasignación de búferes temporales y idas y vueltas a HBM. Por el contrario, un grafo puramente estático es frágil ante formas dinámicas (longitudes de secuencia variables o ramas).
- **Diseño unificado** | SynOP hace coexistir sobre un único `DenseTensor` el motor inmediato de `synop-autograd` (`Tape` en modo inverso, `DualTensor` en modo directo, diferenciación implícita `ImplicitIftSolver` y `NeuralOdeAdjoint`) y el compilador SSA estático de `synop-graph` (`IrGraph` → `DCE`/`CSE`/`Fusion` → `MemoryPlanner` → `SymbolicJitExecutor`, `TieredJitEngine` y `CudaGraphExec`).
- **Soporte de ejecución e idiomas** | `#![forbid(unsafe_code)]` en todo el IR, pases y planificador de memoria de `synop-graph`, reutilización estática de ranuras con 0 asignaciones dinámicas por paso, caché de formas variables basada en `GuardKey7Layer` y paridad en **6 lenguajes de desarrollo: Rust, Python, TypeScript, C99/C++20, C#/Unity y Java 23**.
:::

---

## 1. Cómo gestionan la diferenciación los frameworks existentes

El diseño de diferenciación automática en los frameworks de aprendizaje profundo ha evolucionado en torno a un eje central: **"¿dibujar el grafo en tiempo de ejecución o fijarlo antes de ejecutar?"**.

- **PyTorch (Autograd dinámico → compilación selectiva de grafo)**:
  - Por defecto, cada vez que se invoca una operación tensorial, el motor C++ `Autograd` construye al vuelo un DAG dinámico de retropropagación compuesto por nodos `grad_fn` y aristas (*Define-by-Run*). Permite usar `if`/`for` de Python y depuradores estándar, pero al terminar `loss.backward()` el grafo se descarta y se repiten la latencia de lanzamiento y la asignación temporal en cada paso.
  - Para mitigarlo, `torch.compile` (TorchDynamo + AOTAutograd + Inductor) extrae conjuntamente la pasada directa e inversa para fusionar kernels y reutilizar búferes estáticos. Sin embargo, las formas dinámicas o efectos secundarios en Python generan rupturas de grafo (*graph breaks*) y sobrecarga de recompilación.

```mermaid
flowchart LR
    PT1["Llamada a operación forward"]:::copper
    PT2["Ejecución inmediata de kernel"]:::copper
    PT3["Registro en DAG dinámico grad_fn"]:::copper
    PT4["Ejecución inversa loss.backward()"]:::teal
    PT5["Descarte del DAG y actualización de parámetros"]:::slate
    PT6["torch.compile: fusión Dynamo/AOTAutograd"]:::teal
    PT1 --> PT2 --> PT3 --> PT4 --> PT5
    PT1 --> PT6 --> PT5
```

- **TensorFlow (grafo estático → cinta inmediata + AutoGraph)**:
  - TensorFlow 1.x declaraba primero un grafo de cálculo (`tf.Graph`) e insertaba estáticamente los nodos de retropropagación dentro del mismo grafo (*Define-and-Run*). Era fuerte en despliegue y optimización, pero incómodo para flujo de control dinámico y depuración.
  - TensorFlow 2.x migró a ejecución inmediata con `tf.GradientTape` como modo predeterminado, y en las zonas críticas aplica `@tf.function` + AutoGraph para compilar funciones Python en grafos estáticos y destinos XLA.

```mermaid
flowchart LR
    TF1["v2: entrada a GradientTape"]:::copper
    TF2["Ejecución inmediata y registro en cinta"]:::copper
    TF3["Retroceso con tape.gradient()"]:::teal
    TF4["Actualización apply_gradients()"]:::slate
    TF0["v1 / @tf.function"]:::slate
    TF5["Trazado estático de tf.Graph"]:::teal
    TF6["Compilación XLA y ejecución por lotes"]:::teal
    TF1 --> TF2
    TF2 --> TF3
    TF3 --> TF4
    TF0 --> TF5
    TF5 --> TF6
    TF6 --> TF4
```

- **JAX (trazado funcional + transformaciones `jvp`/`vjp`/`transpose`)**:
  - Hace fluir valores abstractos (*tracers*) por funciones puras sin estado para extraer una representación intermedia en formato SSA (`Jaxpr`), y combina transformaciones de programa como modo directo (`jvp`), modo inverso (`vjp`) y transposición (`transpose`) para unificar derivadas de orden superior y compilación XLA.
  - A cambio de una composición matemática coherente y una potente fusión XLA, los efectos secundarios, estados mutables y flujos de control dependientes de datos deben expresarse mediante primitivas específicas como `lax.cond`/`lax.scan`.

```mermaid
flowchart LR
    JX1["Función pura + entrada Tracer"]:::copper
    JX2["Extracción de IR SSA Jaxpr"]:::copper
    JX3["Transformación jvp / vjp / transpose"]:::teal
    JX4["Optimización y fusión XLA HLO"]:::teal
    JX5["Invocación del ejecutable compilado"]:::slate
    JX6["Retorno del nuevo árbol de parámetros"]:::slate
    JX1 --> JX2
    JX2 --> JX3
    JX3 --> JX4
    JX4 --> JX5
    JX5 --> JX6
```

| Framework | Modelo base de diferenciación | Momento de creación y diferenciación | Fortalezas | Compromiso representativo |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | DAG dinámico `grad_fn` (+ `AOTAutograd`) | Registro en ejecución (extracción previa en `torch.compile`) | Ramas y depuración naturales, ecosistema | Coste de lanzamiento/asignación por paso, *graph breaks* en ramas dinámicas |
| **TensorFlow** | `tf.GradientTape` (+ `@tf.function`) | v1 estático / v2 cinta en ejecución y XLA | Optimización estática de producción, herramientas de despliegue | Diferencias de comportamiento entre ruta cinta y `@tf.function` |
| **JAX** | Transformación funcional `Jaxpr` (`jvp`, `vjp`, `grad`) | Trazado y compilación posterior (XLA) | Composición de orden superior/modo directo, fusión fuerte | Restricción de función pura, recompilación al cambiar formas |
| **SynOP** | `Tape`, `DualTensor`, `IFT/ODE` + `IrGraph` estático | Selección por objetivo (comparte `DenseTensor`) | Coexistencia de ejecución inmediata, compilación estática y modo directo/implícito | El constructor backward estático de `IrGraph` se centra en CE/MSE |

SynOP separa las ventajas y limitaciones de este linaje para permitir alternar según necesidad, sobre la misma representación de tensor, entre investigación dinámica y diferenciación especializada (`Tape`, `DualTensor`, `IFT/ODE`) y compilación SSA estática con 0 asignaciones (`IrGraph` + `MemoryPlanner` + `CudaGraphExec`).

```mermaid
flowchart LR
    SY1["DenseTensor único"]:::copper
    SY2["Inmediato: Tape / Dual / IFT"]:::copper
    SY3["Actualización tras validar VerifiedGrads"]:::slate
    SY4["Ruta estática: IrGraph + generación Bwd"]:::teal
    SY5["DCE/CSE/Fusion + plan de ranuras"]:::teal
    SY6["Reproducción en lote CUDA Graph / JIT"]:::slate
    SY1 --> SY2
    SY2 --> SY3
    SY1 --> SY4
    SY4 --> SY5
    SY5 --> SY6
```

---

## 2. Términos clave previos

- **Diferenciación automática inmediata (*Eager / Define-by-Run Autograd*)**: Ejecuta el kernel inmediatamente al llamar la operación mientras acumula en una cinta los registros necesarios para la retropropagación (`TapeNode`). Permite diferenciar directamente modelos con `if`/`for` de Python o topologías dependientes de los datos de entrada.
- **Modo inverso VJP (`Tape`) vs modo directo JVP (`DualTensor`)**:
  - **Modo inverso (*Reverse-Mode, VJP*)**: Propaga derivadas desde una pérdida escalar $L$ hacia todos los parámetros (óptimo para $\mathbb{R}^N \to \mathbb{R}^1$, base del entrenamiento estándar en deep learning).
  - **Modo directo (*Forward-Mode, JVP*)**: Propaga conjuntamente el valor y el vector tangente $(x, \dot{x})$ como un par (`DualTensor`) (esencial para $\mathbb{R}^1 \to \mathbb{R}^M$, producto Jacobiano-vector, derivadas de orden superior y ecuaciones en derivadas parciales de PINNs).
- **IR SSA (*Static Single Assignment*)**: Representación intermedia en la que cada valor (`ValueId`) del grafo se define exactamente una vez y permanece inmutable. Como ningún valor se sobrescribe, es matemáticamente seguro demostrar la eliminación de código muerto (`DCE`), la eliminación de subexpresiones comunes (`CSE`) y la reutilización de búferes según intervalos de vida (`[def_step, last_use_step]`).
- **Fusión de kernels (*Kernel Fusion*)**: Optimización que agrupa operaciones consecutivas limitadas por memoria —como `Add` seguido de `RmsNorm`— en un único kernel (`FusedAddRmsNorm`, `FusedRegionIr`) para eliminar viajes intermedios de escritura y lectura sobre HBM (VRAM).
- **Checkpointing de activaciones (*Activation Checkpointing / Recomputation*)**: Técnica que evita guardar todas las activaciones intermedias durante la pasada directa; almacena solo los límites de segmento y recalcula el tramo (`begin_checkpoint`/`end_checkpoint`) en la retropropagación para reducir el techo de VRAM.
- **CUDA Graph (`CUgraphExec`)**: Funcionalidad que graba en un stream cientos de lanzamientos individuales de kernels GPU una sola vez (`capture_cuda_graph`) y los reproduce en pasos posteriores con una única llamada `cuGraphLaunch` (`replay_cuda_graph`), eliminando la latencia de despacho de la CPU host.

---

## 3. Problemas que ocurren y cómo los resuelve SynOP

Los frameworks de aprendizaje profundo enfrentan siempre dos requisitos opuestos:

1. **Cuellos de botella de usar solo ejecución inmediata (`Tape`)**:
   - En lotes pequeños o pasos de decodificación, la latencia de lanzamiento de kernels en CPU supera el tiempo real de cómputo en GPU.
   - Cada operación elemento a elemento como `Add → RmsNorm` o `Bias → GELU` repite lecturas y escrituras en HBM.
   - Al desconocer el grafo posterior hasta finalizar cada operación, es imposible reutilizar globalmente los búferes de activaciones intermedias.
2. **Límites de usar solo grafos puramente estáticos**:
   - En modelos con ramas condicionales, longitudes de secuencia variables o iteraciones de punto fijo (DEQ/Neural ODE), cada cambio de forma desata una tormenta de recompilaciones (*recompilation storm*).

SynOP resuelve esta tensión con una **ejecución dual + capa de guardias simbólicas**:
- Para **exploración, control de flujo dinámico y diferenciación para ML científico**, utiliza directamente `Tape` (modo inverso), `DualTensor` (modo directo y orden superior), `ImplicitIftSolver` (diferenciación implícita de punto fijo) y `NeuralOdeAdjoint` (retropropagación en tiempo continuo) de `synop-autograd`.
- Para **bucles repetitivos de entrenamiento e inferencia de alto rendimiento**, congela el `IrGraph` SSA mediante `GraphTracer` o `GraphBuilder` y lo compila con `optimize_graph` → `MemoryPlanner` → `GraphExecutor` para ejecutarlo con **0 asignaciones por paso + kernels fusionados + `AdamW` dentro del grafo + reproducción única de `CUgraphExec`**.
- Para **tramos con longitud de secuencia variable, cambio de precisión o intercambio de adaptadores LoRA**, `SymEngine` + `GuardKey7Layer` (`SymbolicGuardCache`) + `SymbolicJitExecutor` almacenan en caché las claves formadas por dimensiones simbólicas, época de precisión y etiqueta de adaptador, evitando recompilaciones innecesarias.

---

## 4. Cómo se procesa realmente la retropropagación dentro del framework

Ambos motores implementan la misma regla de la cadena, pero difieren fundamentalmente en **cuándo y mediante qué estructura calculan, acumulan y almacenan los gradientes**.

### 4-1. Retropropagación en tiempo de ejecución de `Tape` dinámico (`synop-autograd/src/tape.rs`)
1. **Registro forward (`OpRecord`)**: Al llamar `tape.matmul(&a, &b)` o `tape.sdpa(...)`, ejecuta el kernel de inmediato y añade `(requires_grad, OpRecord)` al final de `Tape.nodes: Vec<TapeNode>`. `OpRecord` no retiene todo el grafo, sino únicamente las entradas mínimas (`NodeId`) y estadísticas auxiliares (`rstd` de `RmsNorm`, `lse` y `o` de `SDPA`) exigidas por la fórmula backward.
2. **Recorrido VJP inverso en 1 pasada**: Al invocar `backward_from_loss(loss_id)`, crea `GradStore { grads: Vec<Option<DenseTensor>> }` de igual longitud que los nodos, coloca un gradiente aguas arriba `1.0` en el nodo de pérdida y recorre `nodes` de atrás hacia adelante (`(0..len).rev()`) una sola vez.
3. **Ejecución de VJP local y acumulación multi-consumidor (*Fan-out Accumulation*)**:
   - Si el nodo actual recibe un gradiente aguas arriba $dY$, ejecuta de inmediato el kernel VJP local de su `OpRecord`. Por ejemplo, para $Y = A B^T$ calcula $dA = dY \cdot B$ y $dB = dY^T \cdot A$.
   - Cuando un tensor alimenta varias operaciones (como conexiones residuales `x + f(x)` o pesos compartidos), `GradStore::accumulate()` suma mediante `add(ctx, &existing, &grad)` si ya existe entrada en `grads[target]`, o la escribe directamente si está vacía.
4. **Puerta de seguridad numérica**: Al finalizar la retropropagación, `VerifiedGrads::verify()` comprueba la ausencia de `NaN`/`Inf` mediante un latch de dispositivo de 4 bytes antes de entregar los gradientes a `AdamW::step`, impidiendo que valores corruptos contaminen los pesos.

### 4-2. Retropropagación en tiempo de compilación de `IrGraph` SSA estático (`synop-graph/src/autodiff.rs`)
1. **Generación de la retropropagación como nodos SSA**: `build_ce_backward_graph` / `build_mse_backward_graph` no ejecutan derivadas en tiempo de ejecución; en **tiempo de compilación anexan los nodos `IrOp` backward (`RmsNormBwd`, `SwiGluBwd`, `CausalSdpaBwd`, `EmbeddingBwd`, etc.) detrás del `IrGraph` forward para formar un único grafo conjunto (`joint: IrGraph`)**.
2. **`grad_map` estático y nodos `Add` explícitos**: Recorre los nodos forward en orden topológico inverso (`(0..fwd_node_count).rev()`) mapeando el `ValueId` de gradiente de cada valor en `grad_map: HashMap<ValueId, ValueId>`. Ante múltiples consumidores (*fan-out*), inserta explícitamente nodos `IrOp::Add` en el grafo para representar la suma.
3. **Principio de época de recálculo (`epoch = g + 1`) en checkpointing**:
   - Con `enable_checkpointing == true`, la primera vez que el backward entra en un segmento de checkpoint `g`, clona (`val_remat_map`) los nodos forward del segmento `g` a partir de sus entradas límite (`ValueId`) asignándoles una nueva época (`epoch = g + 1`) y los inserta justo antes de los nodos backward.
   - **Motivo clave de separar épocas**: Si un pase posterior `cse_pass` fusionara la pasada forward (`epoch = 0`) con el recálculo (`epoch = g + 1`) por ser idénticos, las activaciones forward sobrevivirían hasta el final del backward y se anularía el ahorro de memoria. En SynOP, `cse_pass` elimina duplicados **solo dentro de la misma época**, de modo que los tensores intermedios forward terminan su vida útil pronto y `MemoryPlanner` reasigna de inmediato esas ranuras.
4. **Optimización DAG única de forward + backward + optimizador**: Al residir forward y backward en un mismo `IrGraph`, `dce_pass` elimina ramas completas que no requieren derivada, mientras `fusion_pass` y `MemoryPlanner` reutilizan las ranuras liberadas en el forward como búferes de gradiente en el backward.

### 4-3. Rutas de diferenciación especializadas sin cinta (`DualTensor`, `IFT`, `Neural ODE`)
- **Modo directo `DualTensor`**: Calcula simultáneamente el valor $y$ y el vector tangente $\dot{y} = J_f(x)\dot{x}$ en una sola pasada forward sin construir cinta backward (admite derivadas de orden superior mediante anidamiento de `DiffLevelId`).
- **Diferenciación implícita (`ImplicitIftSolver`, `NeuralOdeAdjoint`)**: Guardar en cinta toda la trayectoria de una iteración de punto fijo $z^* = f_\theta(z^*, x)$ o de un integrador ODE continuo hace explotar la memoria con el número de pasos. SynOP resuelve el sistema lineal del teorema de la función implícita (IFT) en el punto de convergencia $z^*$ o integra en reversa la ecuación adjunta continua para obtener gradientes exactos en memoria $O(1)$.

---

## 5. Arquitectura principal

:::cards
- **Autodiferenciación inmediata (`synop-autograd`)** | `Tape`, `TrackedTensor`, `GradStore` y `VerifiedGrads` en modo inverso; `DualTensor` (anidamiento `DiffLevelId`) en modo directo; `ImplicitIftSolver`, `NeuralOdeAdjoint` y `pinn_pde_derivatives` para diferenciación implícita
- **IR SSA estático y pases (`synop-graph`)** | Arena densa `IrGraph` (`ValueId`, `NodeId`, `IrOp`), backward estático (`build_ce_backward_graph`, `build_mse_backward_graph`), `DCE → CSE (ámbito por época) → Fusion → DCE` y `general_fusion_pass` basado en políticas (`FusedRegionIr`)
- **Planificador de memoria y verificación de alias** | `MemoryPlanner::plan` logra 0 asignaciones dinámicas por paso mediante coloreado *best-fit* de barrido lineal sobre `[def_step, last_use_step]`; `PointsToAliasDb::verify_hazard_free` bloquea riesgos de sobrescritura de búferes
- **JIT por niveles, AOT y CUDA Graph** | `SymbolicJitExecutor` + `GuardKey7Layer` (formas simbólicas, época de precisión, etiquetas LoRA), `TieredJitEngine` (JIT `x86_64` AVX2+FMA / codegen PTX y SPIR-V / AOT v3 `SynopModelContainer`), `GraphExecutor::capture_cuda_graph` + `InGraphAdamWState`
:::

```mermaid
flowchart TD
    subgraph EAGER["Motor de ejecución inmediata (synop-autograd)"]
        FWD["Ejecución forward<br/>TrackedTensor / DualTensor"]:::copper
        TAPE["Registro dinámico<br/>Tape(VJP) · ForwardDual(JVP) · IFT/ODE"]:::copper
        BWD["Retropropagación y validación<br/>GradStore -> VerifiedGrads"]:::copper
    end

    subgraph STATIC["Compilador SSA estático (synop-graph)"]
        TR["Construcción del grafo<br/>GraphTracer / GraphBuilder -> IrGraph"]:::teal
        AD["Autodiff estático y checkpointing<br/>build_ce/mse_backward_graph + época de recálculo"]:::teal
        OPT["Pases de optimización<br/>DCE -> CSE -> Fusion(FusedRegionIr) -> DCE"]:::teal
        MEM["Memoria y seguridad<br/>MemoryPlanner(barrido lineal) + PointsToAliasDb"]:::teal
        EXEC["Backend de ejecución<br/>GraphExecutor · SymbolicJitExecutor · CudaGraphExec"]:::teal
    end

    FWD --> TAPE
    TAPE --> BWD
    TR --> AD
    AD --> OPT
    OPT --> MEM
    MEM --> EXEC
    EXEC -->|"acierto de caché replay_cuda_graph() / GuardKey7Layer"| EXEC
```

---

## 6. Diferencia frente a enfoques tradicionales

:::compare
- **Uso exclusivo de `Tape` inmediato** | Asigna nuevos `TapeNode` y búferes intermedios en cada paso. Al desconocer los intervalos de vida globales entre operaciones, aumenta el pico de memoria de activaciones y no permite fusionar kernels como `Add + RmsNorm` ni reproducir con un único `cuGraphLaunch`.
- **`IrGraph` SSA estático + `SymbolicJitExecutor`** | Ejecuta `optimize_graph` y `MemoryPlanner::plan` una sola vez al compilar para preasignar búferes `SlotSpec` y lograr 0 asignaciones dinámicas por paso. Agrupa forward, backward e `InGraphAdamWState` en un único `CudaGraphExec` y minimiza recompilaciones ante formas variables con la caché simbólica `GuardKey7Layer`.
:::

---

## 7. Flujo de ejecución y mapeo en 6 lenguajes de desarrollo

:::steps
1. **Selección del modo de ejecución**: Las fases de exploración con control de flujo dependiente de datos, derivadas de orden superior o PINN/ODE se ejecutan de inmediato con `Tape`/`DualTensor`/`ImplicitIftSolver` de `synop-autograd`.
2. **Captura de grafo SSA y generación backward estática**: Los bloques de entrenamiento o inferencia con patrón fijo se construyen como `IrGraph` mediante `GraphTracer` (o `GraphBuilder`), añadiendo cuando corresponde límites de `checkpoint` y `build_ce_backward_graph`/`build_mse_backward_graph`.
3. **Optimización de pases y plan de ranuras estáticas**: `GraphExecutor::compile()` (o `compile_jit()` para fusión en CPU) ejecuta `DCE → CSE → Fusion → DCE` y `MemoryPlanner::plan`, preasignando una única vez `input_buffers`, `slot_buffers` y `output_buffers` y verificando riesgos de memoria con `PointsToAliasDb`.
4. **Optimizador dentro del grafo y reproducción CUDA Graph**: En bucles de entrenamiento, `enable_in_graph_adamw()` integra incluso el paso del optimizador dentro del grafo y repite `capture_cuda_graph()` → `replay_cuda_graph()`. Para despliegue, `TieredJitEngine::freeze_to_aot_v3_bytes()` congela el artefacto en `SynopModelContainer`.
5. **Invocación equivalente en 6 lenguajes**: `Tape`, `AdamW`, `GraphBuilder`, `IrGraph`, `GraphExecutor` y `SymbolicJitExecutor` son accesibles con idéntica semántica vía C99 ABI (`synop_c_autograd.h`, `synop_c_graph.h`) desde **Rust, Python (`synop.autograd`, `synop.graph`), TypeScript (`synop-node`), C99/C++20 (`synop/graph.hpp`), C#/Unity (`SynOP.Graph`) y Java 23 (`rs.synop.graph`)**.
:::

---

## 8. Limitaciones actuales y precauciones

- **Alcance del generador backward estático**: `autodiff.rs` dentro de `IrGraph` provee actualmente `build_ce_backward_graph` y `build_mse_backward_graph`. Las funciones de pérdida personalizadas arbitrarias o ramas dependientes de datos (`if loss > threshold`) deben usar la ruta `Tape` de `synop-autograd`.
- **Requisitos de arquitectura para JIT nativo en CPU**: El compilador JIT nativo W^X AVX2+FMA de `x86_jit.rs` se activa únicamente en hosts `x86_64`; en CPUs no-x86 como `aarch64` cae automáticamente a la ruta de intérprete seguro `FusedRegionIr::eval_cpu_tensors`.
- **Restricciones de captura CUDA Graph**: `capture_cuda_graph()` requiere que no haya sincronización con el host (copias D2H ni asignación dinámica de memoria) dentro del segmento capturado; cuando cambian las formas de entrada, deben rellenarse hasta el techo `slot_capacity_rows` de `SymbolicJitExecutor` o recapturarse mediante `GuardKey7Layer`.

---

:::details Especificación de implementación (matriz de símbolos clave de `synop-autograd` y `synop-graph`)

| Símbolo | Crate / Módulo | Rol e invariantes principales |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` / `GradStore` | `synop-autograd/src/tape.rs` | Cinta dinámica de autodiferenciación en modo inverso; bloquea propagación de NaN/Inf mediante `VerifiedGrads` |
| `DualTensor` / `ForwardDualGuard` | `synop-autograd/src/forward_dual.rs` | Motor JVP de modo directo y orden superior con anidamiento de `DiffLevelId` |
| `ImplicitIftSolver` / `NeuralOdeAdjoint` | `synop-autograd/src/implicit.rs` | Diferenciación implícita de punto fijo (IFT VJP), adjunto continuo RK4 y derivadas parciales PINN |
| `IrGraph` / `GraphBuilder` / `GraphTracer` | `synop-graph/src/ir.rs`, `tracer.rs` | IR SSA en arena densa (`ValueId(u32)`, `NodeId(u32)`) y épocas de checkpoint |
| `dce_pass` / `cse_pass` / `fusion_pass` | `synop-graph/src/passes.rs` | Eliminación de código muerto por DFS inverso, CSE conmutativo por época, `FusedAddRmsNorm`/`FusedBiasAct` |
| `general_fusion_pass` / `FusedRegionIr` | `synop-graph/src/fusion.rs` | Fusión de subgrafos DAG generales basada en `FusionPolicy` y huella estructural (`structural_fingerprint`) |
| `MemoryPlanner::plan` / `PointsToAliasDb` | `synop-graph/src/passes.rs`, `alias_guard_aot.rs` | Coloreado de ranuras *best-fit* `[def_step, last_use_step]` (0 asignaciones) + verificación de ausencia de riesgos |
| `SymEngine` / `GuardKey7Layer` / `SymbolicJitExecutor` | `synop-graph/src/sym_engine.rs`, `tiered_jit.rs` | Prueba simbólica de dimensiones, caché invalidada por época de precisión y adaptador LoRA |
| `GraphExecutor` / `InGraphAdamWState` | `synop-graph/src/executor.rs` | Preasignación estática de búferes, `AdamW` en grafo, `capture_cuda_graph` / `replay_cuda_graph` |
| `TieredJitEngine` / `SynopModelContainer` | `synop-graph/src/tiered_jit.rs`, `x86_jit.rs` | JIT `x86_64` AVX2+FMA, generación de código PTX/SPIR-V, congelación y carga AOT v3 |
:::
