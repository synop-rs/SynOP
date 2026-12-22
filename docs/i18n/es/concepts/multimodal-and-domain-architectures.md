# Generación multimodal y arquitecturas de extensión de dominio

:::tldr
- **Problema que resuelve** | La fragmentación que obliga a mantener *frameworks*, extensiones C++ y *pipelines* de compilación separados para generación de imagen/vídeo/audio, renderizado neuronal 3D (`3DGS`/`NeRF`), plegamiento de proteínas (geometría `SE(3)`) y grafos (`GNN`).
- **Diseño unificado** | Sobre el mismo núcleo `DenseTensor` · `CachingAllocator` · `PortModule` · `ParamOverlay` (LoRA/cuantización), SynOP monta de forma modular **visión (`synop-vision`), audio (`synop-audio`), generación multimodal (`multimodal_gen.rs` · `diffusion_flow.rs`), renderizado 3D/vóxeles (`synop-3d`), geometría 3D/proteínas (`bio_attn.rs` · `EquivariantTpLayer`) y grafos/ciencia (`gnn.rs` · `scientific.rs`)**.
- **Ejecución y lenguajes** | Todos los *crates* de dominio mantienen `#![forbid(unsafe_code)]` y 0 dependencias C++ externas; los módulos clave de generación y geometría (`MMDiTBlock` · `AudioVisualSyncBlock` · `CausalConv3d` · `ConvTranspose1d` · `SnakeActivation` · `TriangleAttention` · `TriangleMultiplicativeUpdate` · `InvariantPointAttention`) se invocan directamente desde **6 lenguajes de desarrollo (Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23)**.
:::

---

## 1. Términos clave que conviene conocer

- **Generación multimodal (`Diffusion` / `Rectified Flow` / `MMDiT`)**: paradigma generativo que reconstruye progresivamente representaciones latentes de imagen, vídeo o audio a partir de ruido gaussiano. **`Rectified Flow`** interpola en línea recta entre ruido y datos ($x_t = (1-t)x_0 + t\epsilon$) para lograr alta calidad en pocos pasos, y **`MMDiT`** (`SD3` · `Flux` · `Veo`) mantiene modulaciones `AdaLN-Zero` y proyecciones `QKV` independientes para el flujo visual/audio y el flujo de texto/condición al ejecutar atención bidireccional conjunta.
- **Guía libre de clasificador (`CFG`, Classifier-Free Guidance)**: técnica que amplifica la diferencia entre la predicción condicionada (`cond`) y no condicionada (`uncond`) por un factor $w$ ($\hat{\epsilon} = \epsilon_\varnothing + w(\epsilon_c - \epsilon_\varnothing)$) para reforzar la alineación con el *prompt*, audio o imagen.
- **Convolución 3D causal temporal (`CausalConv3d`) y activación periódica (`SnakeActivation`)**:
  - **`CausalConv3d`**: en VAE 3D de vídeo (`Wan-VAE` · `CogVideoX` · `Sora`), añade relleno `(kT - 1)` únicamente hacia el pasado (izquierda) del eje temporal `T` para impedir que el fotograma `t` consulte fotogramas futuros `> t`.
  - **`SnakeActivation`**: función de activación periódica de forma $x + \frac{1}{\alpha}\sin^2(\alpha x)$ empleada en vocoders de síntesis de voz y música (`BigVGAN` · `DAC`) para reconstruir con estabilidad señales periódicas de alta frecuencia.
- **Representaciones 3D diferenciables (`3D Gaussian Splatting` y `HashGrid NeRF`)**:
  - **`3DGS` (3D Gaussian Splatting)**: modela la escena con decenas de miles a millones de elipsoides gaussianos 3D (posición, covarianza, opacidad y armónicos esféricos de color), los proyecta a pantalla 2D mediante **proyección EWA (Elliptical Weighted Average)** y los rasteriza de forma diferenciable con mezcla alfa de delante hacia atrás.
  - **`HashGrid NeRF` (Instant-NGP)**: consulta las esquinas de rejillas multirresolución mediante hash espacial (`(x·p1 ^ y·p2 ^ z·p3) mod T`) para coordenadas $(x,y,z)$, interpola trilinealmente y reconstruye color y densidad con una pequeña MLP e integración volumétrica.
- **Equivarianza / invarianza `SE(3)` y marco rígido (`Rigid3D`)**: el grupo de rotaciones y traslaciones en el espacio 3D se denomina **`SE(3)`**. En predicción molecular y proteica (`AlphaFold2/3` · `NequIP` · `MACE`), la consistencia física exige que al rotar o trasladar todas las coordenadas las predicciones escalares no cambien (**invarianza**) y las vectoriales roten exactamente igual (**equivarianza**).
- **Paso de mensajes (`GNN`) y operador neuronal de Fourier (`FNO2D`)**:
  - **`GNN`**: actualiza representaciones de nodo en grafos irregulares agregando rasgos de nodos y aristas vecinos (`index_select` → `scatter_add_dim`: `GATv2` · `GraphSAGE` · `GIN` · `MPNN` · `R-GCN`).
  - **`FNO2D`**: aplica convolución en espacio frecuencial mediante FFT 2D para aprender campos físicos continuos (como ecuaciones en derivadas parciales, PDE) independientemente de la resolución.

---

## 2. El problema y cómo unifica SynOP los dominios

Un *pipeline* real de aprendizaje profundo no termina en un LLM de texto. Al combinar generación multimodal (vídeo + audio + imagen), reconstrucción 3D (integrada en Unity/UE5), biología estructural o simulación molecular y recomendación sobre grafos, el ecosistema tradicional obliga a compilar **extensiones C++/CUDA separadas por dominio (diff-gaussian-rasterization, tiny-cuda-nn, PyG, torchaudio, OpenFold)**, fragmentando el asignador tensorial, la cinta de autodiferenciación, los adaptadores LoRA y la ABI de despliegue.

SynOP resuelve esto fijando **3 contratos centrales (`DenseTensor` + `PortModule` + `ParamOverlay`)** y montando todos los dominios no-LLM sobre las mismas operaciones de Capa 1, pool de memoria y frontera de autodiferenciación:

| Dominio | Crate · módulo de SynOP | Primitivas principales | Ruta de ejecución (CPU / CUDA) |
| :--- | :--- | :--- | :--- |
| **Generación imagen · vídeo** | `synop-nn` (`diffusion_flow.rs`, `multimodal_gen.rs`) | `NoiseFlowScheduler` (DDPM/DDIM/Rectified Flow), `ConditionedDiTBlock`, `MMDiTBlock`, `CausalConv3d`, `PatchEmbed3d`/`Unpatchify3d`, `ConvTranspose3d`, `cfg_combine`/`multi_cfg_combine` | **`MMDiT` · `CausalConv3d` · `PatchEmbed3d` · `CFG` residentes en dispositivo 0-D2H**; `ConvTranspose3d` en pool de hilos multinúcleo |
| **Audio · voz · sincronización AV** | `synop-audio` + `multimodal_gen.rs` | `ConformerBlock`, `RnntTransducerModel`, `ResidualVectorQuantizer` (RVQ), `FsqQuantizer`, `ConvTranspose1d`, `SnakeActivation`, `AudioVisualSyncBlock`, `STFT`/`LogMel`/`MFCC` | **`Conformer` · `RNN-T Joint` · `ConvTranspose1d` · `Snake` · `AVSync` residentes en dispositivo 0-D2H**; `RVQ`/`FSQ` paralelizados en multinúcleo |
| **Backbones de visión** | `synop-vision` (`blocks.rs`, `ops.rs`) + `spatial_attn.rs` | `ConvNeXtBlock`, `SwinTransformerBlock`, `SwinWindowAttention`, `AxialAttention`, `VitVisionBlock`, `MbConvBlock`, `FPN`, `DeformConv2d`, `MSDeformAttn`, `RoIAlign`, `NMS` | **Todo `synop-vision/blocks.rs` residente en dispositivo 0-D2H**; `MSDeformAttn` incluye retropropagación analítica |
| **3D · renderizado diferenciable** | `synop-3d` (`gs3d.rs`, `nerf.rs`, `pointnet.rs`) + `specialized.rs` | `GaussianSplat3dScene` (proyección EWA + composición alfa), `InstantNgpNerfModel` (`HashGrid` multirresolución), `PointNet2SetAbstraction`, `Conv3d`, `SubmanifoldSparseConv3d` (`VoxelRulebook`) | `domains/rendering.rs` + `Conv3d` + `SparseConv3d` con kernels CPU/CUDA y retropropagación analítica |
| **Proteínas · geometría `SE(3)`** | `synop-nn` (`bio_attn.rs`, `specialized.rs`) | `Rigid3D`, `InvariantPointAttention` (`IPA`), `TriangleMultiplicativeUpdate`, `TriangleAttention`, `fape_loss`, `EquivariantTpLayer` ($Y_{lm}$ $l=0,1,2$ + Clebsch-Gordan TP) | **`TriangleMult` · `TriangleAttn` · `EquivariantTpLayer` residentes en dispositivo 0-D2H**; `IPA` paralelizado multinúcleo con invarianza `SE(3)` verificada |
| **Grafos · ML científico · SNN** | `synop-nn` (`gnn.rs`, `scientific.rs`, `snn.rs`) | `GatV2Conv`, `GraphSageConv`, `GinConv`, `MpnnEdgeConv`, `RGcnConv`, `GraphTransformerGpsBlock`, `Fno2dBlock`, `TttLinearBlock`, `AelifSpikingBlock`, `SpikformerBlock` | **`GIN` · `MPNN` · `R-GCN` · `GraphSAGE(Sum/Mean)` residentes en dispositivo 0-D2H**; kernel FFT 2D en `FNO2D` |

---

## 3. Arquitectura principal

:::cards
@card [Pila de generación multimodal] `diffusion_flow.rs` · `multimodal_gen.rs`
Combina `NoiseFlowScheduler` (ruido determinista Philox4x32 + DDPM/DDIM/Rectified Flow) con `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `PatchEmbed3d`, `ConvTranspose1d` y `SnakeActivation` para construir backbones de imagen, vídeo y audio en un solo *framework*.

@card [Renderizado 3D diferenciable] `synop-3d` · `domains/rendering.rs`
Ejecuta `GaussianSplat3dScene` (proyección EWA, ordenamiento por profundidad, mezcla alfa por mosaicos, densificación/poda adaptativa) e `InstantNgpNerfModel` (`HashGrid` multirresolución + integración volumétrica) en Rust `#![forbid(unsafe_code)]` + kernels CUDA sin extensiones C++ externas, apto para embeberse directamente en Unity, UE5 o móvil.

@card [Proteínas y geometría `SE(3)`] `bio_attn.rs` · `EquivariantTpLayer`
Soporta modelos 3D de moléculas y proteínas mediante `InvariantPointAttention` (`IPA`) sobre marcos rígidos `Rigid3D` y `fape_loss`, `TriangleMultiplicativeUpdate` · `TriangleAttention` basados en GEMM por lotes y `EquivariantTpLayer` (armónicos esféricos + Clebsch-Gordan en CPU/CUDA/Autograd).

@card [Contrato común de extensión] `PortModule` · `TensorPacket` · `ParamOverlay`
Todos los bloques de dominio comparten el mismo pool de `DenseTensor`, puertos `TensorPacket` con nombre e inyección no invasiva `ParamOverlay` (LoRA/cuantización), eliminando capas adaptadoras al conectar modalidades.
:::

```mermaid
flowchart TD
    subgraph CORE["Contratos centrales comunes (Capas 0~3)"]
        DT["DenseTensor + CachingAllocator + Philox4x32"]:::copper
        PM["PortModule (TensorPacket) + ParamOverlay (LoRA/Quant)"]:::copper
        L1["Kernels paralelos Capa 1: sdpa · matmul · conv1d/2d/3d · permute_nd · scatter_add_dim"]:::copper
    end

    subgraph GEN["Generación multimodal (imagen · vídeo · audio)"]
        MM["MMDiTBlock · ConditionedDiTBlock · NoiseFlowScheduler"]:::teal
        VID["CausalConv3d · PatchEmbed3d · AudioVisualSyncBlock"]:::teal
        AUD["Conformer · RNN-T · RVQ/FSQ · ConvTranspose1d · Snake"]:::teal
    end

    subgraph PHYS["3D · geometría · grafos · ciencia"]
        R3D["synop-3d: 3DGS (EWA) · HashGrid NeRF · SparseConv3d"]:::teal
        BIO["bio_attn.rs: IPA (SE(3)) · Triangle · EquivariantTp"]:::teal
        GNN["gnn.rs · scientific.rs: GATv2/GIN/R-GCN · FNO2D · TTT"]:::teal
    end

    DT & PM & L1 --> MM & VID & AUD
    DT & PM & L1 --> R3D & BIO & GNN
```

---

## 4. Diferencia frente al enfoque tradicional

:::compare
@col bad Ecosistema fragmentado de extensiones C++/CUDA por dominio
- Obliga a compilar y fijar versiones de extensiones distintas para vídeo DiT (`diffusers`), audio (`torchaudio`), 3DGS (`diff-gaussian-rasterization`), NeRF (`tiny-cuda-nn`), GNN (`PyG`) y proteínas (`OpenFold`).
- Las diferencias de formato tensorial, pool de memoria y generador aleatorio provocan copias adicionales y pérdida de reproducibilidad al unir modalidades.
- Resulta difícil embeber directamente modelos 3DGS, audio o vídeo dentro de motores de juego (Unity/UE5) o entornos JVM/C#.

@col good SynOP: núcleo único + extensiones modulares de dominio
- Visión, audio, generación de vídeo, renderizado 3D (`3DGS`/`NeRF`), proteínas `SE(3)` y GNN comparten un **único `DenseTensor` + `CachingAllocator` + `Philox4x32`**.
- Se compila y distribuye como Rust puro + kernels GPU cargados por `dlopen` en ejecución, sin compilar SDK C++ externos.
- A través del mismo cortafuegos ABI C99, no solo Python sino también **C++20, C#/Unity, Java 23 y TypeScript** ejecutan directamente los mismos módulos generativos y de dominio.
:::

---

## 5. Flujo de ejecución e integración en 6 lenguajes

:::steps
#### 1. Construir codificadores y parcheado por modalidad
Proyecta hacia el espacio común `DenseTensor` usando `PatchEmbed2d` / `ConvNeXtBlock` para imagen, `CausalConv3d` + `PatchEmbed3d` (emitiendo coordenadas `3D M-RoPE` simultáneamente) para vídeo, `LogMelFrontend` / `ConformerBlock` / `RVQ`·`FSQ` para audio y `HashGrid` / `SubmanifoldSparseConv3d` / `Rigid3D` para 3D y moléculas.

#### 2. Acoplar backbones y ejecutar la programación generativa
Ejecuta generación de imagen/vídeo/audio con `NoiseFlowScheduler` (Rectified Flow/DDIM) + `MMDiTBlock` + `AudioVisualSyncBlock` + `cfg_combine`, y predicción estructural de proteínas con `TriangleMultiplicativeUpdate` + `TriangleAttention` + `InvariantPointAttention`.

#### 3. Decodificar y sintetizar/renderizar de forma diferenciable
Genera la salida final convirtiendo latentes de vídeo con `Unpatchify3d` + `ConvTranspose3d`, secuencias latentes de audio con `ConvTranspose1d` + `SnakeActivation` y escenas 3D con `GaussianSplat3dScene::render_camera` (3DGS) o `InstantNgpNerfModel` (`HashGrid` NeRF).

#### 4. Invocar los mismos módulos desde 6 lenguajes de desarrollo
Los 10 módulos (`MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `SwinWindowAttention`, `AxialAttention`, `TriangleAttention`, `TriangleMultiplicativeUpdate` e `InvariantPointAttention`) están expuestos y verificados en los 6 lenguajes: **Rust · Python (`synop.nn`) · TypeScript (`synop-node`) · C99 (`synop_c_nn.h`) · C++20 (`synop/nn.hpp`) · C#/Unity (`SynOP.Nn`) · Java 23 (`rs.synop.nn.AttentionModules`)**.
:::

---

## 6. Limitaciones y precauciones actuales

- **Frontera de host en 3DGS, NeRF y utilidades auxiliares**: aunque `synop-compute::domains::rendering` implementa kernels CUDA para rasterización 3DGS, codificación `HashGrid` y renderizado volumétrico, parte del preprocesamiento de cámara y densificación/poda (`densify_and_prune`) en las envolturas superiores (`synop-3d/src/gs3d.rs`, `pointnet.rs`) atraviesa rutas CPU de host.
- **Módulos sin kernel CUDA fusionado dedicado**: `MMDiTBlock`, `AudioVisualSyncBlock`, `CausalConv3d`, `ConvTranspose1d`, `SnakeActivation`, `ConformerBlock`, `RNN-T Joint`, `TriangleMult/Attn` y `GIN`/`MPNN`/`R-GCN` corren en ruta residente en dispositivo 0-D2H (CUDA + CPU multinúcleo). En cambio, `ConvTranspose3d`, `InvariantPointAttention` (`IPA`), `MSDeformAttn` y `RVQ`/`FSQ` se ejecutan hoy sobre el pool de hilos CPU multinúcleo y aún no cuentan con kernels CUDA fusionados independientes.
- **Cobertura FFI de utilidades 3D y generación**: `ConvTranspose3d`, `PatchEmbed3d`/`Unpatchify3d`, `MSDeformAttn` y `fape_loss` son actualmente exclusivos de Rust (`synop-nn`) y no disponen todavía de envolturas FFI para otros lenguajes.

---

:::details Especificación de implementación (ecuaciones clave: Rectified Flow · Snake · SE(3) IPA/FAPE · 3DGS EWA · HashGrid)
**1. Rectified Flow y CFG multicondición (`diffusion_flow.rs` · `multimodal_gen.rs`)**:

$$
x_t = (1 - t)\,x_0 + t\,\epsilon, \qquad v_\theta(x_t, t) \approx \epsilon - x_0
$$

$$
\hat{v} = v_\varnothing + \sum_{k} w_k\,(v_{c_k} - v_\varnothing)
$$

**2. Activación Snake para vocoders de audio (`multimodal_gen.rs`)**:

$$
\operatorname{Snake}_\alpha(x) = x + \frac{1}{\alpha}\sin^2(\alpha x)
$$

**3. Pérdida FAPE `SE(3)`-invariante para plegamiento de proteínas (`bio_attn.rs`)**:

$$
\mathcal{L}_{\text{FAPE}} = \frac{1}{N M} \sum_{i=1}^{N}\sum_{j=1}^{M}
\frac{\min\!\left(\left\| T_{\text{pred}, i}^{-1}(x_{\text{pred}, j}) - T_{\text{true}, i}^{-1}(x_{\text{true}, j}) \right\|_2,\; d_{\text{clamp}}\right)}{Z}
$$

**4. Proyección EWA y composición alfa en 3D Gaussian Splatting (`synop-3d` · `domains/rendering.rs`)**:

$$
\Sigma_{3D} = R\, S\, S^\top R^\top, \qquad
\Sigma_{2D} = J\, W\, \Sigma_{3D}\, W^\top J^\top + \epsilon I
$$

$$
C = \sum_{i=1}^{K} c_i\,\alpha_i \prod_{j=1}^{i-1}(1 - \alpha_j), \qquad
T_i = \prod_{j=1}^{i-1}(1 - \alpha_j)
$$

**5. Hash espacial multirresolución Instant-NGP (`HashGrid`, `domains/rendering.rs`)**:

$$
h(x, y, z) = \bigl((x \cdot \pi_1) \oplus (y \cdot \pi_2) \oplus (z \cdot \pi_3)\bigr) \bmod T,
\qquad \pi_1 = 1,\; \pi_2 = 2{,}654{,}435{,}761,\; \pi_3 = 805{,}459{,}861
$$
:::
