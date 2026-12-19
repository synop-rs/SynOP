# 07 — Transpilador central SynOP y reescritor quirúrgico de código fuente (`synop-translate`)

`synop-translate` (**Eje Interop 1**, `#![forbid(unsafe_code)]`, **0 crates externos**, cero `.unwrap()` en rutas de producción) convierte a **SynOP en el hub central obligatorio** para la conversión autónoma de código entre frameworks, la traducción bidireccional de disposiciones de pesos y la certificación de equivalencia numérica en vivo a través de **7 dialectos de ML**:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

Tanto si conviertes un `config.json` de un LLM de HuggingFace a JAX Flax NNX, como si portas un prototipo de investigación en PyTorch con ramas dinámicas de caché KV a SynOP Rust/Python, o certificas que los pesos remapeados producen activaciones numéricamente idénticas entre frameworks, cada artefacto pasa por un único hub en Rust auditable.

---

## 1. Por qué la arquitectura hub-and-spoke (`N -> SynOP -> N`) supera a los traductores por pares (`N × N`)

Los conversores ingenuos entre frameworks escriben puentes directos entre cada par de frameworks (`PyTorch -> Flax Linen`, `Flax Linen -> PyTorch`, `PyTorch -> Flax NNX`, `HF -> Pure JAX`, …). Para $N = 7$ dialectos, una malla completa requiere $N(N - 1) = 42$ traductores independientes:

- **Deriva cuadrática**: Corregir un fallo de permutación de filas en RoPE o una discrepancia en la aproximación GELU en `PyTorch -> Flax Linen` deja silenciosamente desincronizados a `HF -> Flax NNX`, `Flax NNX -> PyTorch` y `PyTorch -> Pure JAX`.
- **Comprobaciones de seguridad duplicadas**: La detección de mutaciones in-place, el levantamiento de RNG con estado, el marcado de máscaras causales y las reglas de disposición Conv2d 4D acaban reimplementándose de manera inconsistente en cada par.
- **Ausencia de oráculo numérico compartido**: Sin una única implementación de referencia canónica, cada puente por pares inventa su propio banco de pruebas ad-hoc de equivalencia, y los errores compartidos por dos frameworks pasan desapercibidos.

SynOP reemplaza los puentes por pares $N \times N$ por una **arquitectura Hub-and-Spoke** ($2N = 14$ radios orbitando en torno a una única Fuente Única de Verdad en Rust):

1. **Ingesta** cualquier fuente soportada (AST de Python, `config.json` de HuggingFace o JSON del IR canónico) hacia el hub.
2. **Purifica, verifica y certifica** una sola vez en Rust puro (`DialectVerifier` + `WeightTranslator` + `HubOracle`).
3. **Proyecta** limpiamente hacia cualquiera —o hacia los 7— dialectos destino con paridad matemática exacta, un `MigrationReceipt` auditable y un script independiente de remapeo de pesos safetensors.

### Arquitectura hub-and-spoke de modo dual

El código de ML del mundo real pertenece a dos categorías diferenciadas: **modelos arquitectónicos estáticos** (LLMs/ViTs dirigidos por configuración, MLPs residuales, bloques estándar encoder/decoder) y **modelos con lógica de control dinámica en el anfitrión** (`if use_cache:`, `for layer in self.layers:`, `while`, particionado de caché KV, enrutamiento MoE, retornos múltiples en tupla/diccionario). SynOP gestiona ambos sin fricción mediante una API unificada (`mode="auto" | "canonical" | "rewrite"`):

```mermaid
flowchart TD
    SRC["Entrada fuente<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>o config.json de HuggingFace"] --> DET{"mode='auto'<br/>¿Flujo de control dinámico?"}

    DET -->|"No (Modelo estático / Config HF)"| CAN["Modo canónico<br/>Ingesta AST / Ingesta HF -> IR SynopCanonicalModel"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>RNG con estado -> PhiloxRng<br/>Auditoría MaskSafe e hiperparámetros"]
    VER --> ORA["HubOracle + synop-inspect<br/>Pesos PhiloxRng + Oráculo dorado f64<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>División/Fusión QKV, Permutación RoPE"]
    ORA & WT --> EMI["CodeEmitter de 7 destinos<br/>(Una fuente canónica -> los 7 destinos)"]

    DET -->|"Sí (if / for / while / Caché KV / ModuleList)"| SRW["SourceRewriter AST quirúrgico<br/>Preserva el flujo de control y lógica del anfitrión"]
    SRW <-->|"Cada consulta de símbolo y kwarg"| REG["RewriteRegistry del Hub Rust (SSOT)<br/>58 CanonicalOpKeys<br/>N -> Canónico SynOP -> N"]
    SRW --> DIFF["Código fuente destino reescrito + Diff unificado<br/>+ Script de remapeo de pesos + Avisos JAX JIT"]
```

### Cómo elegir el modo adecuado

| Modo | Regla de selección | Ideal para | Salidas clave |
| :--- | :--- | :--- | :--- |
| `mode="auto"` *(predeterminado)* | Invoca `has_dynamic_control_flow(source)` | Pipelines de migración de propósito general | Selecciona automáticamente `canonical` o `rewrite` |
| `mode="canonical"` | Conversión explícita a IR estático o cualquier `config.json` de HF | Tejido simultáneo a 7 destinos, certificación `HubOracle`, equivalencia en vivo con PyTorch/HF | JSON del IR verificado, código destino, `WeightRemapPlan`, `HubCertificationReport` |
| `mode="rewrite"` | Preservar literalmente el flujo de control Python del anfitrión | Decodificadores con caché KV, bucles `nn.ModuleList`, compuertas MoE, retornos en tupla/diccionario | Código reescrito, `diff` unificado, `rewrite_log`, avisos JAX JIT, script de pesos |

---

## 2. Modo 1 — Análisis paso a paso del Hub de IR canónico (`mode="canonical"`)

### Paso 2.1: Anatomía del IR `SynopCanonicalModel` (`crates/synop-translate/src/ir.rs`)

En el centro del Modo 1 se encuentra `SynopCanonicalModel` (`CANONICAL_IR_SCHEMA_VERSION = 1`), un IR en Rust puro sin dependencias externas con ida y vuelta estricta en JSON RFC 8259 (`SynopCanonicalModel::to_json()` / `from_json()`).

Cada modelo canónico captura cinco secciones estructuradas:
- **Dialectos y puertos tipados**: `source_dialect` (una de las 7 variantes de `FrameworkDialect`: `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `inputs` y `outputs` tipados (`TensorPort { name, shape, dtype }` sobre `F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`) y `metadata`.
- **15 `LayerKind` de alto nivel** (`layers: Vec<LayerSpec>`):
  - Proyecciones centrales y embeddings: `Linear`, `Embedding`, `Conv2d`, `Dropout`
  - Normalización: `RmsNorm`, `LayerNorm`, `GroupNorm`
  - Atención y secuencia: `MultiHeadAttention` (MHA/GQA/MQA + RoPE), `MlaAttention` (atención latente multicabeza), `SsmMamba`
  - Feed-Forward y enrutamiento: `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`
  - Válvula de escape honesta: `Custom { op_name, attrs }` (nunca se descarta en silencio; siempre la reporta `DialectVerifier`)
- **20 `GraphOp` SSA puros** (`nodes: Vec<IrNode>`):
  - `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Inventario canónico de parámetros** (`params: Vec<ParamSpec>`):
  - Cada parámetro se normaliza a la disposición canónica de SynOP (`OutIn` para pesos lineales `[out, in]`, `Oihw` para Conv2d `[O, I, kH, kW]`, Q/K/V sin fusionar), etiquetado con `ParamRole` (`Weight | Bias | Buffer | TiedAlias`) y `tied_to: Option<String>` opcional.
- **Rastro de auditoría de purificación** (`rewrites: Vec<RewriteRecord>`):
  - Registra cada purificación automática aplicada por el hub (`kind`, `location`, `detail`).

```json
{
  "schema_version": 1,
  "name": "ResidualMlp",
  "source_dialect": "pytorch",
  "architecture_family": "mlp",
  "inputs":  [{ "name": "x", "shape": [-1, 32], "dtype": "f32" }],
  "outputs": [{ "name": "n3", "shape": [-1, 32], "dtype": "f32" }],
  "layers": [
    { "name": "norm", "kind": { "type": "RmsNorm", "dim": 32, "eps": 1e-6 } },
    { "name": "fc1",  "kind": { "type": "Linear", "in_features": 32, "out_features": 32, "bias": true } }
  ],
  "nodes": [
    { "id": "n1", "op": { "type": "CallLayer", "layer_name": "norm" }, "inputs": ["x"], "mask_safe": false },
    { "id": "n2", "op": { "type": "CallLayer", "layer_name": "fc1" },  "inputs": ["n1"], "mask_safe": false },
    { "id": "n3", "op": { "type": "Add" }, "inputs": ["x", "n2"], "mask_safe": false }
  ],
  "params": [
    { "name": "fc1.weight", "shape": [32, 32], "dtype": "f32", "role": "weight", "layout": "out_in", "tied_to": null }
  ],
  "rewrites": [
    { "kind": "inplace_to_ssa", "location": "node:n3", "detail": "purified in-place op `+=` on node `n3` to pure SSA `Add`" }
  ]
}
```

### Paso 2.2: `DialectVerifier` — Purificación automática y auditoría estructural (`verifier.rs`)

Antes de emitir cualquier código destino o plan de pesos, `DialectVerifier::purify_and_verify(&mut model)` ejecuta siete pases deterministas y produce un `VerificationReport` respaldado por `synop-inspect::InspectReport`:

1. **Purificación de mutaciones in-place (`inplace_to_ssa`)**: Cualquier `GraphOp::InPlaceFlagged` capturado desde la ingesta AST de PyTorch se reescribe automáticamente a SSA puro y se registra en `model.rewrites`:
   - `+=` / `add_` → `GraphOp::Add`
   - `-=` / `sub_` → `GraphOp::Sub`
   - `*=` / `mul_` → `GraphOp::Mul`
   - `relu_` → `GraphOp::Relu` · `silu_` → `GraphOp::Silu` · `gelu_` → `GraphOp::Gelu` · `tanh_` → `GraphOp::Tanh` · `sigmoid_` → `GraphOp::Sigmoid`
   - Cualquier operación in-place desconocida no puede purificarse con seguridad y emite un hallazgo `SeverityLevel::Critical` (`inplace_unpurifiable`) que bloquea la emisión de código.
2. **Levantamiento de RNG con estado (`stateful_rng_to_philox`)**: Cualquier `GraphOp::RandomNormal` con `prng_key` vacío se eleva automáticamente a un flujo determinista con clave (`synop_philox_key_{idx}`), garantizando la pureza de JAX y la reproducibilidad entre frameworks.
3. **SSA acíclico con definición antes de uso**: Verifica IDs únicos de capas/nodos/entradas, ordenación topológica def-before-use y referencias `CallLayer` válidas.
4. **Invariantes de hiperparámetros**: Rechaza dimensiones no positivas (`dim == 0`), `eps` no finito o no positivo, divisibilidad GQA inválida (`num_heads % num_kv_heads != 0`), probabilidad de dropout inválida (`p < 0` o `p >= 1`) y `Scale::factor` no finito.
5. **Propagación de marca `MaskSafe`**: Rastrea la introducción de `-inf` por máscara causal (`GraphOp::CausalMask`) a través de nodos posteriores y verifica la purificación por Softmax (`MaskSafe -> Finite`) para que los logits enmascarados nunca filtren `-inf` a capas finitas aguas abajo.
6. **Síntesis de parámetros canónicos y auditoría de alias `tied_to`**: Sintetiza los `ParamSpec` faltantes en disposición canónica y confirma que cada destino `tied_to` exista en `model.params`.
7. **Avisos honestos de operadores `Custom` y `coverage_pct`**: Cualquier `LayerKind::Custom` o `GraphOp::CustomOp` emite un `SeverityLevel::Warn` explícito y actualiza `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`, sin marcadores silenciosos.

### Paso 2.3: `HfIngest` — 11 familias de arquitecturas HuggingFace (20 `model_type`s) (`hf_ingest.rs`)

`ingest_hf_config_json(config_json, model_name_override)` analiza archivos `config.json` de HuggingFace directamente en Rust puro (cero `serde_json`), lee automáticamente subconfiguraciones multimodales anidadas (`text_config` para Gemma, `vision_config` para ViT/DINOv2/SigLIP) y expande limpiamente hasta `DEFAULT_MAX_EXPANDED_LAYERS = 64` bloques:

| # | Familia | Cadenas `model_type` | Capas canónicas expandidas en `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `Linear` (`lm_head`, `tied_to` opcional) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + sesgo QKV / metadatos QK-norm] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + metadatos de ventana deslizante + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (lee `text_config` anidado) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + `RmsNorm` final + `lm_head` compartido |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [rangos LoRA KV/Q + dim de cabeza RoPE] + `RmsNorm` + `SwiGluMlp` denso o `MoeBlock` disperso) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + `RmsNorm` final + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` final + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | Embedding de parches `Conv2d` (lee `vision_config` anidado) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [no causal] + `LayerNorm` + `GeluMlp`) + `LayerNorm` final |
| 10 | **Whisper** | `whisper` | Tronco de características de audio `Conv2d` de 2 capas + $L \times$ bloques encoder (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` final |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Proyección `Linear` de parches/latentes + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [no causal] + `GeluMlp`/`SwiGluMlp`) + proyección final `Linear` |

Al emitir hacia `target="huggingface"`, `CodeEmitter` produce tanto el módulo Python ejecutable `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) **como** un archivo complementario `receipt.extra_files["config.json"]` listo para `AutoConfig.from_pretrained(...)`.

### Paso 2.4: `WeightTranslator` — Álgebra exacta de disposición bidireccional (`weights.rs`)

Como cada parámetro en `SynopCanonicalModel` reside en una única disposición de memoria canónica (`OutIn`, `Oihw`, Q/K/V sin fusionar), `WeightTranslator` construye un `WeightRemapPlan` (JSON) auditable y genera un **script independiente y ejecutable en Python 3 para remapeo de safetensors** con matemática de índices verificada contra desbordamiento:

| Variante `WeightTransform` | Frontera de framework | Permutación matemática exacta | Kernel Rust / Python / C99 |
| :--- | :--- | :--- | :--- |
| `Identity` | Copias con igual disposición (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ ↔ Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` → Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` → PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | `c_attn` / `qkv_proj` fusionado ↔ `q_proj`, `k_proj`, `v_proj` separados | División / concatenación por filas a lo largo de `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama intercalado `(re₀, im₀, …)` → HuggingFace mitad-dividida | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace mitad-dividida → Meta Llama intercalado | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | `lm_head.weight` compartido ↔ `embed_tokens.weight` | Copia el tensor fuente canónico y valida su finitud | `TiedAlias { source_key }` |

#### Ejecución del script emitido de remapeo de pesos

Cada `MigrationReceipt` incrusta `receipt.weight_remap_script`: un script independiente en Python 3 que utiliza `numpy` y `safetensors.numpy` con una guarda integrada `_check_finite(...)` que rechaza `NaN`/`Inf` antes de escribir el checkpoint destino:

```bash
# 1. Extract the emitted weight remapping script from a MigrationReceipt
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'

# 2. Convert a PyTorch/HF safetensors checkpoint into Flax NNX layout
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

### Paso 2.5: `HubOracle` y certificación de equivalencia en vivo (`oracle.rs` + `transpiler.py`)

Traducir únicamente la sintaxis no basta: una transpuesta omitida o un `eps` discordante degradan silenciosamente la calidad del modelo. SynOP proporciona un pipeline de verificación de dos niveles:

1. **`HubOracle` en Rust puro (`certify_hub=True`)**:
   - Inicializa de manera determinista cada parámetro canónico mediante `PhiloxRng` (`init_deterministic_params(model, seed)`).
   - Ejecuta el grafo canónico en Rust puro usando **productos escalares y reducciones acumulados en `f64`** (`execute_canonical_f32`) para eliminar la cancelación catastrófica.
   - Ejecuta `certify_model_hub` sobre varios tamaños de lote (`batch_dims=(1, 2, 4)`), invocando `synop-inspect::NormChecker` (detectando normas explosivas o evanescentes de parámetros/activaciones) y `synop-inspect::GradientChecker` (verificación por diferencias finitas centrales de hasta 64 coordenadas).
2. **Ejecución cruzada en vivo (`verify_live_torch=True` / `verify_huggingface_live`)**:
   - `verify_pytorch_equivalence` compila el módulo PyTorch emitido en memoria, carga los pesos exactos `PhiloxRng`, ejecuta tanto el modelo PyTorch en vivo como el `HubOracle` en Rust sobre entradas de prueba deterministas en `batch_dims=(1, 2, 4)` y verifica `max_abs_err`, `max_rel_err`, `cosine_similarity` y `non_finite_count`.
   - `verify_huggingface_live` compila el código emitido de `PretrainedConfig` + `PreTrainedModel` y ejecuta un pase forward real con `transformers` + `torch` para verificar logits finitos y formas exactas de salida.

```python
from synop import translate as st

# Full Hub Certification + Live PyTorch vs Rust HubOracle verification
receipt = st.transpile_code(
    flax_nnx_source,
    target="pytorch",
    certify_hub=True,         # PhiloxRng + f64 HubOracle + NormChecker + GradientChecker
    verify_live_torch=True,   # Compiles & runs emitted PyTorch live vs Rust HubOracle
    batch_dims=(1, 2, 4),
    seed=42,
)
print(receipt.to_markdown())
assert receipt.certification["certified"] is True
assert receipt.live_equivalence["all_passed"] is True
assert receipt.live_equivalence["worst_max_abs_err"] < 1e-5

# Weave ONE HuggingFace config.json into ALL 7 targets at once, then verify HF live
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
hf_check = st.verify_huggingface_live(
    woven["huggingface"].code,
    woven["huggingface"].extra_files["config.json"],
    batch_size=2,
    seq_len=4,
)
assert hf_check["all_finite"] is True
```

> **Caso real de estudio de paridad numérica — PyTorch `F.gelu(x)` (`erf` exacto) frente a `approximate="tanh"` (JAX y SynOP)**
>
> Un fallo numérico silencioso muy conocido aparece cada vez que se convierte un modelo GELU entre PyTorch y JAX/Flax:
> - **Por defecto en PyTorch**, `F.gelu(x)` evalúa la CDF gaussiana exacta usando $\operatorname{erf}(x / \sqrt{2})$.
> - **Por defecto en JAX**, `jax.nn.gelu(x)` (`approximate=True`) y **SynOP** evalúan la aproximación tanh de Hendrycks & Gimpel:
>   $$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
>
> Alrededor de $x \approx \pm 0.8$, estas dos curvas difieren en `~2.1e-4` **por capa**; a lo largo de un Transformer de 24 capas, esa discordancia se acumula por encima de `1e-3` y rompe la paridad de logits. SynOP elimina esta discrepancia en el hub: tanto `CodeEmitter` (Modo 1) como `RewriteRegistry` (Modo 2) emiten explícitamente `F.gelu(x, approximate="tanh")` para PyTorch y `jax.nn.gelu(x, approximate=True)` para JAX/Flax, logrando de forma constante `max_abs_err < 1e-5` y `cosine_similarity > 0.999999`.

---

## 3. Modo 2 — Análisis paso a paso de la reescritura quirúrgica de código fuente (`mode="rewrite"` / `"auto"`)

### Por qué el flujo de control dinámico no debe aplanarse

El trazado estático de grafos falla en cuanto un modelo contiene lógica real de inferencia o entrenamiento:
- Ramas autorregresivas de caché KV (`if use_cache:` / `if past_key_value is not None:`)
- Bucles `nn.ModuleList` (`for idx, block in enumerate(self.layers):`)
- Bucles `while` dinámicos, enrutamiento Mixture-of-Experts o métodos auxiliares que devuelven tuplas/diccionarios (`return logits, new_cache`)

Aplanar todo esto en un único DAG estático elimina ramas o fija en duro una única ruta trazada. Cuando `has_dynamic_control_flow(source)` detecta cualquiera de estas construcciones, `mode="auto"` activa automáticamente el **Reescritor Quirúrgico de AST (`SourceRewriter`)** (`python/synop/translate/source_rewriter.py`).

### El `RewriteRegistry` SSOT de 58 operadores en Rust (`crates/synop-translate/src/rewriter.rs`)

Incluso en el Modo 2, **no se permite ningún atajo directo framework-a-framework**. Cada capa AST, operación tensorial, llamada a método y argumento por nombre pasa por el `RewriteRegistry` en Rust mediante `N -> CanonicalOpKey -> N`:

- **58 `CanonicalOpKey` en 8 categorías**:
  - **10 Capas / Contenedores**: `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential`
  - **7 Activaciones**: `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax`
  - **11 Aritmética y elemento a elemento**: `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip`
  - **4 Reducciones**: `sum`, `mean`, `max`, `argmax`
  - **13 Forma y construcción**: `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like`
  - **2 Atención / Contracción**: `sdpa`, `einsum`
  - **3 RNG con estado**: `randn`, `randn_like`, `rand`
  - **8 Mutaciones in-place**: `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid`

#### Proyecciones de símbolos y argumentos por nombre del hub (`dim↔axis`, `keepdim↔keepdims`, `bias↔use_bias`, `eps↔epsilon`)

| Expresión fuente (PyTorch) | Clave del Hub SynOP | Proyección `jax_flax_nnx` | Proyección `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |

> **Caso real de estudio de trampa de aliasing en PyTorch — Por qué `h = x; h += delta` corrompe silenciosamente `x`**
>
> Considera un bucle residual común escrito en PyTorch:
> ```python
> h = x
> for layer in self.layers:
>     delta = layer(h)
>     delta.relu_()
>     h += delta  # <-- BUG: mutates caller's `x` in place through alias `h`!
> ```
> En PyTorch, `h = x` vincula un segundo nombre exactamente al mismo almacenamiento subyacente. Ejecutar `h += delta` sobrescribe `x` en silencio, corrompiendo conexiones residuales, tensores KV en caché o disparando `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`. En JAX, la mutación in-place está directamente prohibida.
>
> El `SourceRewriter` de SynOP purifica ambas mutaciones dentro del bucle a SSA puro dejando intacto el bucle `for`:
> ```python
> delta = jnn.relu(delta)
> h = h + delta
> ```
> `x` nunca se muta, cada tensor intermedio es SSA inmutable y el módulo reescrito es tanto puro para JAX como seguro para el autograd de PyTorch.

### Levantamiento de RNG con estado, avisos JAX JIT, diffs y esqueletos `synop_rust`

- **Levantamiento a `jax.random.split`**: Dentro de ramas o bucles dinámicos, `torch.randn_like(h)` se reescribe en:
  ```python
  rng_key, _synop_subkey_1 = jax.random.split(rng_key)
  noise = jax.random.normal(_synop_subkey_1, h.shape)
  ```
  y `SourceRewriter` inyecta automáticamente `rng_key=None` en la firma del método contenedor (mientras que `synop_python` lo reescribe como `sc.randn_like(h, seed=...)` determinista).
- **Avisos de ramas dependientes de datos en JAX JIT**: Al apuntar a JAX/Flax, las condiciones que leen reducciones tensoriales (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) se preservan sin romper la lógica del anfitrión, se anotan en línea con `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` y se enumeran en `receipt.warnings`.
- **Rastro de auditoría completo**: Cada reescritura devuelve `receipt.diff` (parche unificado estándar), `receipt.rewrite_log` (registro estructurado de reglas por nodo), `receipt.warnings` y un `receipt.weight_remap_script` generado en Rust.
- **Esqueletos estructurales Python dinámico → `synop_rust`**: Los modelos estáticos emiten estructuras y métodos forward completos y compilables en Rust. Las reescrituras de flujo de control dinámico de Python dirigidas a `synop_rust` emiten esqueletos estructurales Rust `struct` + `if`/`for` con marcadores explícitos `// TODO(synop-hub)` allí donde las expresiones dinámicas de Python requieran anotaciones de tipos estáticos en Rust.

```python
from synop import translate as st

receipt = st.transpile_code(dynamic_kv_cache_pytorch, target="jax_flax_nnx", mode="auto")
assert receipt.mode == "rewrite"
print(receipt.diff)          # Exact unified diff of surgical rewrites
print(receipt.warnings)      # JAX JIT data-dependent branch notices (if any)
print(receipt.rewrite_log)   # Every CanonicalOpKey applied

# Or target SynOP Python directly (runs natively on Rust `snn`/`sc` kernels!)
synop_rw = st.rewrite_source(dynamic_kv_cache_pytorch, target="synop_python")
```

---

## 4. Invocación de `synop-translate` en los 6 lenguajes

Dado que `synop-translate` se exporta mediante `crates/synop-ffi` (**20 símbolos C99 puros** + **2 PODs de disposición fija**: `SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) y `crates/synop-node` (**22 operaciones N-API**), cada lenguaje anfitrión invoca exactamente el mismo hub en Rust.

### 1. Python (`synop.translate`)
```python
from synop import translate as st

receipt = st.transpile_hf_config(llama_cfg_json, target="jax_flax_linen", certify_hub=True)
w_flax = st.transpose_2d_f32(w_pytorch_out_in, rows=64, cols=32)
```

### 2. Rust (`synop_translate`)
```rust
use synop_translate::{FrameworkDialect, HubOracle, SynopTranslationHub};

let receipt = SynopTranslationHub::transpile_hf_config(
    llama_cfg_json,
    FrameworkDialect::JaxFlaxNnx,
    Some("TinyLlama"),
)?;
let cert = HubOracle::certify_model_hub(&receipt.canonical_model, &[1, 2, 4], 42)?;
assert!(cert.is_certified());
```

### 3. TypeScript (`@synop-rs/synop`, `SynopTranslateHub`)
```ts
import { translate } from "@synop-rs/synop";

const receipt = translate.SynopTranslateHub.transpileHfConfig(llamaCfg, "jax_flax_nnx");
const wFlax: Float32Array = translate.SynopTranslateHub.transpose2dF32(wTorch, 64, 32);
const rule = translate.SynopTranslateHub.translateSymbolThroughHub("pytorch", "torch.cat", "jax_flax_nnx");
console.log(receipt.weight_entry_count, rule?.target_symbol);
```

### 4. C++20 (`synop/translate.hpp`, `-fno-exceptions -fno-rtti`)
```cpp
#include "synop/translate.hpp"

auto receipt = synop::translate::transpile_hf_config(llama_cfg_json, "pytorch", "TinyLlama");
if (!receipt) {
    std::fprintf(stderr, "translate failed: %.*s\n",
                 static_cast<int>(receipt.error().len), receipt.error().message);
    return 1;
}
auto plan = synop::translate::build_weight_plan(ir_json, "jax_flax_linen");
```

### 5. C# / .NET / Unity (`SynOP.Translate.SynopTranslationHub`)
```csharp
using SynOP.Translate;

var receipt = SynopTranslationHub.TranspileHfConfig(llamaCfgJson, "jax_flax_nnx", "TinyLlama");
if (!receipt.IsOk) throw new InvalidOperationException(receipt.Error.Message);
var hwio = SynopTranslationHub.TransposeOihwToHwioF32(oihwWeights, o: 16, i: 3, kh: 3, kw: 3);
```

### 6. Java 23 Panama FFM (`SynopTranslate`) y Kotlin Multiplatform (`SynopTranslateKmp`)
```java
// Java 23 (jvm/synop-java) — confined Arena + automatic synop_string_free in finally
SynopResult<String> receiptJson = SynopTranslate.transpileHfConfig(llamaCfgJson, "pytorch", "TinyLlama");
if (!receiptJson.isOk()) throw new IllegalStateException(receiptJson.error().message());
```
```kotlin
// Kotlin Multiplatform commonMain (jvm/synop-kmp) — runs on JVM, Android, and iOS
val receipt = SynopTranslateKmp.transpileHfConfig(llamaCfgJson, targetDialect = "jax_flax_nnx")
val plan = SynopTranslateKmp.buildWeightPlan(irJson, targetDialect = "jax_flax_nnx")
```

---

## 5. Alcance, matriz de verificación y límites honestos

### Matriz de verificación de extremo a extremo en vivo

| Lenguaje / Destino | Crate / Suite | Cobertura verificada |
| :--- | :--- | :--- |
| **Núcleo Rust** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 crates externos) |
| **FFI C99 puro** | `crates/synop-ffi` | **5 / 5 PASS** (20 símbolos C99 + `synop_string_free`, PODs verificados estáticamente `48B`/`32B`) |
| **Python (cero deps + ML en vivo)** | `python/synop/translate` | **102 / 102** PASS en `.venv` sin dependencias + **17 / 17** en vivo con `torch 2.10.0` + `transformers 4.57.6` + ejecución en vivo de kernels Rust de SynOP (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) tanto para modelos estáticos canónicos como para modelos dinámicos `if`/`for`/`ModuleList` |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** pruebas Node 20 PASS (22 ops N-API de traducción, `tsc --noEmit` estricto) |
| **C99 y C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (C99 estricto `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` bajo `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verificado `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

### Límites honestos y consejos prácticos

- **La ejecución en tiempo de ejecución de JAX es opcional**: Los destinos generados `jax_flax_linen`, `jax_flax_nnx` y `jax_pure` se verifican mediante `ast.parse` + `compile` y álgebra exacta en Rust de transposición de pesos (`OutIn <-> InOut`, `OIHW <-> HWIO`, división/fusión QKV, permutación RoPE). La ejecución real de JAX requiere instalar `jax` y `flax` en tu entorno Python.
- **Python dinámico → `synop_rust`**: Los modelos canónicos estáticos emiten estructuras y funciones forward completas y compilables en Rust. Las reescrituras de flujo de control dinámico de Python dirigidas a `synop_rust` emiten esqueletos estructurales `struct` + `if`/`for` con marcadores explícitos `// TODO(synop-hub)` donde las expresiones dinámicas de Python requieran anotaciones estáticas de tipos en Rust.
- **Los operadores personalizados nunca se descartan en silencio**: Las capas u operadores no reconocidos permanecen explícitos como `LayerKind::Custom` / `GraphOp::CustomOp`, emiten un `SeverityLevel::Warn` y reducen `verification.coverage_pct` con total transparencia para que puedas revisar cada brecha antes del despliegue.
- **Revisa siempre `receipt.warnings` antes de desplegar en JAX**: Examina cualquier anotación `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` antes de envolver código reescrito en `@jax.jit`.
