# Generación multimodal y arquitecturas de extensión por dominio

:::tldr
- **Objetivo** | Ver cómo SynOP unifica visión (`synop-vision`), audio (`synop-audio`), generación de imagen/video/audio (`MMDiTBlock`, `CausalConv3d`, `AudioVisualSyncBlock`, `ConvTranspose1d`, `SnakeActivation`), renderizado 3D diferenciable (`3DGS`, `HashGrid NeRF`), geometría `SE(3)` de proteínas (`IPA`, `TriangleAttention`) y GNN sobre un único núcleo `DenseTensor` + `PortModule` + `ParamOverlay`.
- **Pipeline** | Codificadores de modalidad -> Backbones (`MMDiTBlock` / `NoiseFlowScheduler` / `IPA` / `GNN`) -> Decodificadores y renderizadores diferenciables (`3DGS` / `HashGrid NeRF`)
- **Garantía** | `#![forbid(unsafe_code)]`, cero SDKs C++ externos, rutas 0-D2H residentes en dispositivo y paridad en 6 lenguajes de programación.
:::

---

## 1. Dos modelos complementarios de renderizado neuronal

Las escenas 3D neuronales equilibran la representación de entrenamiento, el costo de consulta y el tamaño en despliegue. `synop-3d` incluye ambos paradigmas principales lado a lado con cero dependencias externas y `#![forbid(unsafe_code)]`.

**3D Gaussian Splatting (3DGS)** almacena una nube explícita de gaussianas 3D anisotrópicas que se proyectan en elipses 2D y se componen de adelante hacia atrás. **Instant-NGP NeRF** almacena un campo de radiancia implícito dentro de una tabla hash espacial multirresolución compacta decodificada por un MLP de 2 capas.

:::cards
@card [3DGS] `GaussianSplat3dScene` (`gs3d.rs`)
Mantiene los parámetros entrenables `means3d [N, 3]`, `log_scales [N, 3]`, `quats_wxyz [N, 4]`, `sh_dc [N, 3]` y `opacity_logits [N]`. Implementa `render_camera`, `backward_raster` y control adaptativo de densidad mediante `densify_and_prune`.

@card [EWA + RASTER] Proyección y composición alfa (`rendering.rs`)
`gaussian_3d_project_splats` proyecta la covarianza 3D con linealización afín EWA y ordena profundidades usando `f32::total_cmp` de IEEE-754. `gaussian_splat_rasterize_fwd`/`bwd` ejecuta mezcla alfa de adelante hacia atrás en CUDA NVRTC (`synop_gaussian_splat_rasterize_fwd_f32`) o por bloques paralelos de filas en CPU.

@card [HASHGRID] `HashGridConfig` (`rendering.rs`)
Mapea coordenadas 3D en $[0, 1]^3$ a través de `num_levels` (por defecto `8`) mallas geométricas hacia una tabla de `[L, T, F]` (por defecto `table_size = 4096`, `feat_dim = 2`). Realiza interpolación trilineal de esquinas con hash determinista XOR por primos.

@card [NERF] `InstantNgpNerfModel` (`nerf.rs`)
Empareja `hash_table [L, T, F]` con `mlp_fc1` (ReLU) y `mlp_out` (`[sigma_raw, r, g, b]`). Emplea densidad *softplus*, RGB sigmoide y cuadratura diferenciable de emisión-absorción (`nerf_volume_render_fwd_tensor` / `nerf_volume_render_bwd`).
:::

```mermaid
flowchart TD
    subgraph GS["3D Gaussian Splatting (gs3d.rs)"]
        GPARAM["means3d, log_scales, quats_wxyz<br/>sh_dc, opacity_logits"]:::copper
        EWA["gaussian_3d_project_splats()<br/>EWA Sigma_2D = J W Sigma_3D W^T J^T + 0.3 I"]:::teal
        RAST["gaussian_splat_rasterize_fwd/bwd()<br/>Alfa adelante-atrás + corte temprano T &lt; 1e-4"]:::teal
    end

    subgraph NGP["Instant-NGP HashGrid NeRF (nerf.rs)"]
        COORDS["Coordenadas de muestras [N, 3] en [0, 1]^3"]:::copper
        HASH["hash_grid_encode_fwd/bwd()<br/>Trilineal multirresolución + ngp_spatial_hash"]:::teal
        MLP["mlp_fc1 (ReLU) -&gt; mlp_out<br/>softplus(sigma), sigmoid(RGB)"]:::teal
        VOL["nerf_volume_render_fwd/bwd()<br/>Cuadratura emisión-absorción"]:::teal
    end

    subgraph OUT["Salida compartida en Rust puro"]
        IMG["Imagen RGB, profundidad, transmitancia<br/>Cero crates externos (#![forbid(unsafe_code)])"]
    end

    GPARAM --> EWA --> RAST --> IMG
    COORDS --> HASH --> MLP --> VOL --> IMG
```

---

## 2. La matemática central: proyección EWA, mezcla alfa y hash espacial

En 3DGS, el splatting **Elliptical Weighted Average (EWA)** proyecta cada covarianza 3D $\Sigma_{3D}$ mediante la rotación de vista $W$ y el jacobiano en perspectiva $J$, sumando un filtro paso bajo `0.3 I` para evitar aliasing de subpíxel:

$$
\Sigma_{2D} = J W \Sigma_{3D} W^\top J^\top + 0.3 I
$$

Durante la rasterización de adelante hacia atrás, cada splat evalúa su exponente cónico 2D $p = -\frac{1}{2}(a\,\Delta x^2 + 2b\,\Delta x\Delta y + c\,\Delta y^2)$, omite los splats fuera de $[-20, 0]$ o con $\alpha < 1/255$, acota $\alpha \le 0.99$ y se detiene anticipadamente cuando la transmitancia residual cae por debajo de $10^{-4}$:

$$
C = \sum_i T_i \alpha_i c_i + T_{\text{rem}} c_{\text{bg}}, \qquad
T_{i+1} = T_i (1 - \alpha_i)
$$

En Instant-NGP, cada nivel $l$ calcula la resolución $N_l = \lfloor N_{\text{base}} \cdot b^l \rfloor$, aplica hash a las ocho esquinas del cubo $(x, y, z)$ dentro de una tabla plana de tamaño $T$ e interpola trilinealmente sus vectores de características:

$$
h(x, y, z) = (x \oplus 2654435761\,y \oplus 805459861\,z) \bmod T
$$

:::compare
@col bad Python pesado + extensiones C++/CUDA personalizadas
- Arrastra PyTorch, `nvcc`, `ninja` y cadenas de herramientas *wheel* dependientes de la plataforma solo para renderizar un fotograma.
- Falla o no compila en Unity, Unreal Engine 5, iOS, Android o destinos Web sin Python.
- Bases de código separadas para entrenamiento y motor provocan deriva numérica entre checkpoints y salida en ejecución.
- Profundidades `NaN` sin verificar durante el ordenamiento pueden causar pánico o corromper el orden de los splats.

@col good `synop-3d` en Rust puro (cero crates externos)
- Compila bajo `#![forbid(unsafe_code)]` usando únicamente crates del workspace (`synop-dtype`..`synop-nn`).
- Se incrusta directamente mediante `synop-ffi` / C-ABI en Unity, UE5, juegos de escritorio y apps móviles sin Python.
- Ejecuta las mismas ops analíticas *forward/backward* en hilos de CPU o CUDA NVRTC (`AUDIO_VISION_3D_CUDA_SRC`).
- Ordena splats con `f32::total_cmp` de IEEE-754 y expone `try_gaussian_3d_project_splats` con manejo de errores.
:::

---

## 3. Por qué Rust puro se incrusta en Unity, UE5 y dispositivos móviles

Los motores de videojuegos y las apps móviles distribuyen plugins nativos C/C++ con reglas estrictas de tamaño binario, seguridad y compilación cruzada. Incrustar un intérprete de Python o un pipeline gigante de compilación CUDA rompe el empaquetado móvil y añade gigabytes al tiempo de ejecución.

Como `synop-3d` no tiene crates externos ni bloques `unsafe`, compila limpiamente en una biblioteca nativa compacta junto con `synop-ffi`. Los mismos pesos de escena (`GaussianSplat3dScene` o `InstantNgpNerfModel`) corren de forma determinista en CPUs de desarrollo, dispositivos móviles y estaciones CUDA.

:::steps
#### 1. Elegir 3DGS para escenas explícitas en tiempo real o HashGrid NeRF para campos compactos
Usa `GaussianSplat3dScene` cuando necesites primitivas editables tipo punto con control adaptativo de densidad `densify_and_prune`. Usa `InstantNgpNerfModel` cuando busques una tabla hash de tamaño fijo `[L, T, F]` más un diminuto MLP de 2 capas consultable en cualquier punto 3D.

#### 2. Ejecutar proyección y renderizado mediante `ComputeContext`
En contextos CUDA, `gaussian_splat_rasterize_fwd`, `hash_grid_encode_fwd` y `nerf_volume_render_fwd_tensor` compilan y lanzan kernels NVRTC desde `AUDIO_VISION_3D_CUDA_SRC`. En contextos CPU, ejecutan bucles paralelos por bloques sin cambiar el código llamador.

#### 3. Tener en cuenta el modelo exacto de ejecución del rasterizador
En el kernel actual de `synop-compute::domains::rendering`, `synop_gaussian_splat_rasterize_fwd_f32` lanza una malla 1D paralela por píxel `(height * width).div_ceil(256)` sobre la lista de splats ordenada por profundidad (aún no es un pase agrupado por mosaicos 2D en memoria compartida), manteniendo el kernel conciso y portable en escenas pequeñas y medianas.

#### 4. Entrenar o ajustar fino con pases *backward* analíticos
Llama directamente a `backward_raster`, `backward_hash_grid` y `backward_volume_render` para obtener gradientes exactos de los parámetros de los splats, entradas de la tabla hash, densidades y colores.
:::

---

## 4. Referencia de módulos y configuración

:::details API pública de `synop-3d` y valores por defecto de `HashGridConfig`
| Símbolo | Módulo | Rol / Valor por defecto |
| :--- | :--- | :--- |
| `GaussianSplat3dScene` | `synop-3d::gs3d` | Mantiene `means3d`, `log_scales`, `quats_wxyz`, `sh_dc`, `opacity_logits`; implementa `Module` & `PortModule`. |
| `CameraIntrinsics` | `synop-3d::ops` | Modelo *pinhole*: `width`, `height`, `fx`, `fy`, `cx`, `cy`, `view_r: [f32; 9]`, `view_t: [f32; 3]`. |
| `ProjectedSplatSet` | `synop-3d::ops` | `indices`, `means2d`, `conics`, `colors`, `opacities` y `depths` ordenados por profundidad. |
| `try_gaussian_3d_project_splats` | `synop-compute` | Proyección con errores que rechaza entradas y profundidades `NaN`/`Inf` con `Err(ComputeError::InvalidArgument)`. |
| `InstantNgpNerfModel` | `synop-3d::nerf` | Combina `hash_table [L, T, F]`, `mlp_fc1` (ReLU) y `mlp_out` (4 salidas). |
| `HashGridConfig::default()` | `synop-3d::ops` | `num_levels: 8`, `table_size: 4096`, `feat_dim: 2`, `base_resolution: 8`, `per_level_scale: 1.5`. |
| `ngp_spatial_hash` | `domains/rendering.rs` | Hash XOR por primos: `(x ^ y.wrapping_mul(2_654_435_761) ^ z.wrapping_mul(805_459_861)) % table_size`. |
| `PointNet2SetAbstraction` | `synop-3d::pointnet` | Capa de abstracción de conjuntos para nubes de puntos 3D emparejada con `ball_query_gpu` y `scatter_sum_gpu`. |
:::
