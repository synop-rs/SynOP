# 07 — Transpilador central SynOP y reescritor quirúrgico de código fuente (`synop-translate`)

`synop-translate` (**Eje de interoperabilidad 1**, `#![forbid(unsafe_code)]`, **0 crates externos**) convierte a **SynOP en el núcleo central obligatorio** para la conversión autónoma de código entre frameworks, la traducción de disposiciones de pesos y la certificación de equivalencia numérica entre **7 dialectos**:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

En lugar de escribir frágiles traductores por pares $N \times N$, **todo código fuente pasa por el núcleo central de SynOP** (`N -> SynOP Hub -> N`), garantizando purificación uniforme, álgebra de disposiciones de memoria y verificación numérica.

---

## 1. Arquitectura hub-and-spoke de modo dual

El código real de ML se divide en dos categorías: **modelos arquitectónicos estáticos** (LLMs/ViTs dirigidos por configuración, MLPs residuales, bloques estándar) y **modelos con lógica de control dinámica** (`if use_cache:`, `for layer in self.layers:`, rebanado de caché KV, enrutamiento MoE, retornos de múltiples tuplas).

SynOP gestiona **ambas categorías** mediante una única API unificada (`mode="auto" | "canonical" | "rewrite"`):

```mermaid
flowchart TD
    SRC["Entrada de código fuente<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>o HuggingFace config.json"] --> DET{"mode='auto'<br/>¿Flujo de control dinámico?"}

    DET -->|"No (Modelo estático / Config HF)"| CAN["Modo canónico<br/>Ingesta AST / Ingesta HF -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>RNG con estado -> PhiloxRng<br/>Auditoría MaskSafe e hiperparámetros"]
    VER --> ORA["HubOracle + synop-inspect<br/>Pesos PhiloxRng + Oráculo dorado f64<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV Split/Fuse, RoPE Permute"]
    ORA & WT --> EMI["CodeEmitter de 7 destinos<br/>(Una fuente canónica -> los 7 destinos)"]

    DET -->|"Sí (if / for / while / KV-Cache / ModuleList)"| SRW["SourceRewriter AST quirúrgico<br/>Preserva el flujo de control y la lógica"]
    SRW <-->|"Cada consulta de símbolo y kwarg"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["Código destino reescrito + Diff unificado<br/>+ Script de remapeo de pesos + Avisos JAX JIT"]
```

---

## 2. Modo 1 — Núcleo IR canónico y tejido hacia 7 destinos (`mode="canonical"`)

### Componentes centrales en Rust (`crates/synop-translate/src/`)

| Módulo | Responsabilidad |
| :--- | :--- |
| `ir.rs` | IR `SynopCanonicalModel` (`CANONICAL_IR_SCHEMA_VERSION = 1`), 7 `FrameworkDialect`, 15 `LayerKind` (`Linear`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv2d`, `MultiHeadAttention`, `MlaAttention`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `SsmMamba`, `TransformerBlock`, `Dropout`, `Custom`), 20 `GraphOp` SSA y serialización JSON RFC 8259 de ida y vuelta sin dependencias. |
| `verifier.rs` | `DialectVerifier::purify_and_verify` — purifica automáticamente `InPlaceFlagged` (`+=`, `relu_`, etc.) a SSA puro, eleva claves vacías `RandomNormal` a `synop_philox_key_*`, comprueba ordenación acíclica def-before-use en SSA, valida hiperparámetros y alias de pesos `tied_to`, rastrea la propagación `MaskSafe` e informa `Warn` explícitos + `coverage_pct` para cualquier operador `Custom`. |
| `hf_ingest.rs` | Analiza **11 familias de `config.json` de HuggingFace** (`llama`, `qwen2`/`qwen3`, `mistral`, `gemma`/`gemma2`/`gemma3`, `deepseek_v2`/`deepseek_v3` MLA+MoE, `mixtral`, `mamba`/`mamba2`, `gpt2`/`gpt_neox`, `vit`/`dinov2`/`siglip`, `whisper`, `dit`/`flux`). |
| `weights.rs` | `WeightTranslator` — transformaciones exactas y verificadas de disposición tensorial (`OutIn <-> InOut`, `OIHW <-> HWIO`, `SplitFusedQkv` / `FuseQkv`, `RopeInterleavedToHalf` / `RopeHalfToInterleaved`, `TiedAlias`), exportación del plan en JSON y generación de un script ejecutable independiente de remapeo en NumPy/Safetensors. |
| `oracle.rs` | `HubOracle` — inicialización determinista de pesos con `PhiloxRng`, ejecución forward canónica en Rust puro con acumulación `f64`, `verify_numerical_equivalence` y certificación multilote `certify_model_hub` respaldada por `synop-inspect::NormChecker` + `GradientChecker`. |
| `emitter.rs` | `CodeEmitter` — proyecta un `SynopCanonicalModel` verificado hacia los **7 destinos** (`synop_rust`, `synop_python`, `pytorch`, `huggingface` + `config.json` complementario, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`), conservando paridad matemática exacta entre frameworks (incluido `F.gelu(..., approximate="tanh")` en PyTorch coincidiendo con JAX/SynOP). |

### Ejemplo: tejer un modelo hacia los 7 destinos y certificar en vivo

```python
from synop import translate as st

# 1. Translate Flax NNX -> SynOP Hub -> PyTorch with full Hub Certification & Live PyTorch Equivalence
receipt = st.transpile_code(
    flax_nnx_source,
    target="pytorch",
    certify_hub=True,         # Rust HubOracle + NormChecker + GradientChecker across batch={1,2,4}
    verify_live_torch=True,   # Compiles & runs emitted PyTorch live vs Rust HubOracle
    batch_dims=(1, 2, 4),
)
print(receipt.to_markdown())
print(receipt.code)
print(receipt.weight_remap_script)

# 2. Weave ONE SynOP / PyTorch / HF config source into ALL 7 targets at once
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
rust_code = woven["synop_rust"].code
flax_code = woven["jax_flax_linen"].code
hf_code   = woven["huggingface"].code
hf_config = woven["huggingface"].extra_files["config.json"]
```

---

## 3. Modo 2 — Reescritor quirúrgico híbrido de código fuente (`mode="rewrite"` / `"auto"`)

Cuando un modelo contiene flujo de control dinámico del lenguaje anfitrión (`if`, `for`, `while`, `ModuleList`, rebanado de caché KV, enrutamiento MoE, retornos dict/tuple), `has_dynamic_control_flow(source)` devuelve `True` y `mode="auto"` activa automáticamente el **Reescritor quirúrgico de código fuente AST** (`python/synop/translate/source_rewriter.py`):

- **Motor de reglas SSOT en Rust (`crates/synop-translate/src/rewriter.rs`)**: cada capa, operador, método y argumento nombrado se traduce mediante **58 `CanonicalOpKey`** (`N -> SynOP Canonical -> N`).
  - `torch.cat([h, x], dim=-1)` → `synop::op::concat` → JAX `jnp.concatenate([h, x], axis=-1)` / SynOP Python `sc.cat_dim([h, x], dim=-1)`
  - `h.mean(dim=-1, keepdim=True)` → `synop::op::mean` → JAX `jnp.mean(h, axis=-1, keepdims=True)` / SynOP Python `sc.mean_dim(h, dim=-1, keepdim=True)`
  - `nn.Linear(in, out, bias=True)` → `synop::layer::linear` → Flax Linen `nn.Dense(out, use_bias=True)` / Flax NNX `nnx.Linear(in, out, use_bias=True, rngs=rngs)` / SynOP Python `snn.Linear(in, out, bias=True)`
- **Purificación in-place y de RNG dentro de bucles**:
  - `h += delta` y `delta.relu_()` dentro de bloques `for`/`if` se purifican en el lugar a SSA puro (`h = h + delta`, `delta = jnn.relu(delta)`).
  - `torch.randn_like(h)` con estado dentro de ramas dinámicas se eleva a `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` (con inyección automática de `rng_key=None` en la firma del método) o a `sc.randn_like(..., seed=...)` de SynOP.
- **Avisos de seguridad para JAX JIT**: condiciones dependientes de datos como `if h.sum() > 0:` se conservan y se anotan explícitamente con `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]`.
- **Trazabilidad completa de auditoría**: devuelve `receipt.diff` (parche unificado), `receipt.rewrite_log`, `receipt.warnings` y un `weight_remap_script` generado desde Rust.

### Ejemplo: reescribir un modelo dinámico con caché KV y bucles

```python
from synop import translate as st

# Automatically detects `for` / `if use_cache:` and uses surgical hub-backed rewriting
receipt = st.transpile_code(dynamic_pytorch_source, target="jax_flax_nnx", mode="auto")
assert receipt.mode == "rewrite"
print(receipt.diff)       # Unified diff of exact changes
print(receipt.code)       # Runnable Flax NNX preserving every `if`/`for`/KV-cache branch
print(receipt.warnings)   # Includes any JAX JIT data-dependent branch notices

# Or rewrite directly to live SynOP Python (runs natively on Rust `snn`/`sc` kernels!)
synop_rw = st.rewrite_source(dynamic_pytorch_source, target="synop_python")
```

---

## 4. Alcance honesto y límites de verificación

- **Verificado en vivo de extremo a extremo en los 6 lenguajes**:
  - **Rust**: `synop-translate` **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`) + `synop-ffi` **5 / 5 PASS** (20 símbolos C99 + `synop_string_free`, 2 PODs de disposición fija `48B`/`32B`).
  - **Python**: **102 / 102** PASS sin dependencias en `.venv` + **17 / 17** en vivo con `torch 2.10.0` + `transformers 4.57.6` + ejecución en vivo de kernels Rust de SynOP (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) tanto para modelos estáticos canónicos como para modelos dinámicos multirrama con `if`/`for`/`ModuleList`.
  - **TypeScript (`@synop-rs/synop`, Node-API v9)**: **80 / 80** pruebas PASS en Node 20 (22 operaciones N-API de traducción, `tsc --noEmit` estricto).
  - **C99 y C++20 (`-fno-exceptions -fno-rtti`)**: **14 / 14** CTest PASS (incluyendo C99 estricto `-pedantic`, `synop_translate_test` y `synop_translate_no_except_test`).
  - **C# / Unity (`netstandard2.1` + `net8.0`)**: **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verificado `48B`/`32B`).
  - **Java 23 Panama FFM + Kotlin Multiplatform**: **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS).
- **Sintaxis y álgebra verificadas (entorno de ejecución opcional)**:
  - Los destinos generados `jax_flax_linen`, `jax_flax_nnx` y `jax_pure` se verifican con `ast.parse` + `compile` y la matemática exacta de transposición de pesos en Rust (`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV, RoPE); la ejecución completa en tiempo de ejecución de JAX requiere instalar `jax` y `flax` en tu entorno de Python.
- **Python dinámico → Rust (`synop_rust`)**:
  - Los modelos estáticos emiten estructuras y funciones forward completas y compilables en Rust. Las reescrituras de Python con flujo de control dinámico hacia `synop_rust` emiten esqueletos estructurales de `struct` + `if`/`for` con marcadores explícitos `// TODO(synop-hub)` allí donde las expresiones de Python requieren anotaciones estáticas de tipos de Rust.
