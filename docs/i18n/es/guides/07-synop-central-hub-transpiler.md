# 07 — Transpilador Central Hub y reescritor quirúrgico de código (`synop-translate`)

:::tldr
- **Objetivo** | Convertir modelos ML, pesos y código Python dinámico entre 7 dialectos (`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) mediante un único hub en Rust puro.
- **Orden** | Elegir modo (`auto` / `canonical` / `rewrite`) -> ingerir y purificar (7 pasadas) -> remapear pesos -> certificar con `HubOracle` / runtime en vivo -> emitir 1 o los 7 objetivos.
- **Garantía** | `#![forbid(unsafe_code)]`, 0 crates externos, cero `.unwrap()` en rutas de producción, `max_abs_err < 1e-5` y `cosine_similarity > 0.999999` en puertas de equivalencia en vivo con PyTorch/HF.
:::

## 1. Arquitectura Hub-and-Spoke y selección de modo

`synop-translate` (**Eje de interoperabilidad 1**) sustituye $N(N - 1) = 42$ puentes por pares para $N = 7$ dialectos por $2N = 14$ radios alrededor de una única fuente de verdad en Rust.

:::compare
@col bad Malla por pares ($N \times N = 42$ traductores)
- **Deriva cuadrática**: Corregir una permutación RoPE o la aproximación GELU en `PyTorch -> Flax Linen` deja desincronizados `HF -> Flax NNX` y `PyTorch -> Pure JAX`.
- **Validaciones duplicadas**: La purificación SSA in-place, elevación de RNG, marcado `MaskSafe` y reglas de layout Conv2d divergen entre pares.
- **Sin oráculo común**: Los errores compartidos entre dos frameworks pasan desapercibidos sin una referencia canónica.

@col good Hub-and-Spoke de SynOP ($2N = 14$ radios)
- **Pasada única de verificación**: `DialectVerifier`, `WeightTranslator` y `HubOracle` se ejecutan una sola vez en Rust puro.
- **Álgebra exacta de layouts**: Todo parámetro se normaliza a `OutIn` / `Oihw` / QKV sin fusionar antes de proyectarse al destino.
- **Salida auditable**: Cada conversión entrega el código objetivo, un `MigrationReceipt` y un script autónomo de remapeo safetensors.
:::

`transpile_code(..., mode="auto")` inspecciona la entrada con `has_dynamic_control_flow(source)` y dirige grafos estáticos al **Canonical IR Hub** y control de flujo dinámico en Python (`if`, `for`, `while`, caché KV, `nn.ModuleList`) al **SourceRewriter AST quirúrgico**.

```mermaid
flowchart TD
    SRC["Entrada fuente<br/>PyTorch / HF / Flax / SynOP"]:::copper --> DET{"mode='auto'<br/>¿Control de flujo dinámico?"}

    subgraph CAN_LANE["Modo 1: Hub IR canónico"]
        CAN["Ingesta IR canónica<br/>AST / HF -&gt; SynopCanonicalModel"]
        VER["DialectVerifier + WeightTranslator<br/>7 pasadas SSA · Álgebra de layout"]
        ORA["HubOracle + Emisor 7 objetivos<br/>Oráculo f64 · Los 7 dialectos"]
    end

    subgraph SRW_LANE["Modo 2: Reescritor AST quirúrgico"]
        SRW["SourceRewriter quirúrgico<br/>Preserva if / for / caché KV"]
        REG["RewriteRegistry 58 ops (SSOT)<br/>N -&gt; CanonicalOpKey -&gt; N"]
        DIFF["Código reescrito + Diff<br/>Avisos JIT + script de pesos"]
    end

    REC["MigrationReceipt<br/>Código · Plan de pesos · Auditoría"]:::safe

    DET -->|"Estático / Config HF"| CAN
    CAN --> VER
    VER --> ORA
    ORA --> REC

    DET -->|"Lógica host dinámica"| SRW
    SRW <-->|"Consulta símbolo y kwarg"| REG
    REG --> DIFF
    DIFF --> REC
```

:::compare
@col a Modo 1: Hub IR canónico
- Analiza AST estático de Python, `config.json` de HuggingFace o JSON IR canónico en `SynopCanonicalModel` (`schema_version = 1`).
- Ejecuta las 7 pasadas de `DialectVerifier`, certificación `HubOracle` con `PhiloxRng` + `f64` y tejido de 1 a 7 destinos (`weave_all_targets`).
- Emite código completo y compilable para los 7 objetivos además de `extra_files["config.json"]` para `target="huggingface"`.

@col b Modo 2: Reescritor AST quirúrgico
- Preserva literalmente `if use_cache:`, `for layer in self.layers:`, `while`, enrutado MoE y retornos tupla/dict del código anfitrión.
- Consulta el `RewriteRegistry` de 58 ops en Rust (`N -> CanonicalOpKey -> N`) para cada capa, operación tensorial, método y kwarg (`dim<->axis`, `bias<->use_bias`, `eps<->epsilon`).
- Genera código reescrito, `diff` unificado, `rewrite_log`, avisos de ramas dependientes de datos en JAX JIT y un script de remapeo de pesos.
:::

:::cards
@card [POR DEFECTO] `mode="auto"`
Llama a `has_dynamic_control_flow(source)` para elegir `canonical` en modelos estáticos / configs HF y `rewrite` cuando hay control de flujo dinámico en Python.

@card [ESTÁTICO / CERTIFICAR] `mode="canonical"`
Fuerza emisión desde `SynopCanonicalModel` IR, tejido hacia los 7 objetivos, certificación `f64` en `HubOracle` y comprobaciones de equivalencia en vivo con PyTorch / HuggingFace.

@card [AST DINÁMICO] `mode="rewrite"`
Preserva el control de flujo Python anfitrión mientras purifica alias in-place (`+=`, `relu_`) a SSA y eleva RNG con estado a `jax.random.split` o `sc.randn_like` determinista.
:::

---

## 2. Secuencia de certificación canónica

Toda migración en Modo 1 recorre un pipeline determinista desde la ingesta fuente y la certificación en Rust puro hasta la emisión de destino.

```mermaid
sequenceDiagram
    autonumber
    participant Source as Código / Config HF
    participant Ingest as Ingesta
    participant Verifier as DialectVerifier
    participant Oracle as HubOracle
    participant Weights as WeightTranslator
    participant Emitter as CodeEmitter

    Source->>Ingest: AST Python o config.json
    Ingest->>Verifier: IR SynopCanonicalModel
    Verifier->>Verifier: 7 pasadas (SSA, Philox, MaskSafe)
    Verifier->>Oracle: IR verificado + InspectReport
    Oracle->>Oracle: PhiloxRng + referencia f64 + Norm/Grad
    Verifier->>Weights: ParamSpecs canónicos (OutIn / OIHW)
    Weights->>Emitter: WeightRemapPlan + script safetensors
    Oracle-->>Emitter: HubCertificationReport
    Emitter-->>Source: Código destino (1 o 7) + MigrationReceipt
```

:::steps
#### 1. Ingerir código fuente o configuración HF
Analice AST Python (`transpile_code`), `config.json` de HuggingFace (`ingest_hf_config_json`, compatible con 11 familias / 20 `model_type` y bloques anidados `text_config` / `vision_config`) o JSON IR existente (`SynopCanonicalModel::from_json`) en un único grafo canónico.

#### 2. Purificar y verificar (7 pasadas deterministas)
`DialectVerifier::purify_and_verify(&mut model)` genera un `VerificationReport` respaldado por `synop-inspect::InspectReport`:
1. **`inplace_to_ssa`**: Reescribe `+=`/`add_`, `-=`/`sub_`, `*=`/`mul_`, `relu_`, `silu_`, `gelu_`, `tanh_`, `sigmoid_` a nodos SSA puros; las ops in-place desconocidas emiten `SeverityLevel::Critical` (`inplace_unpurifiable`) y bloquean la emisión.
2. **`stateful_rng_to_philox`**: Eleva nodos `GraphOp::RandomNormal` sin `prng_key` a flujos deterministas `synop_philox_key_{idx}`.
3. **SSA acíclico def-antes-de-uso**: Verifica IDs únicos de capas/nodos/entradas, orden topológico y destinos `CallLayer` válidos.
4. **Invariantes de hiperparámetros**: Rechaza `dim == 0`, `eps` no finito o no positivo, `num_heads % num_kv_heads != 0`, dropout `p < 0` o `p >= 1` y `Scale::factor` no finito.
5. **Propagación de tinte `MaskSafe`**: Rastrea `-inf` desde `GraphOp::CausalMask` y exige purificación Softmax (`MaskSafe -> Finite`).
6. **Síntesis de parámetros y auditoría `tied_to`**: Sintetiza `ParamSpec` canónicos y comprueba que cada alias `tied_to` exista en `model.params`.
7. **Contabilidad honesta de ops `Custom`**: Emite `SeverityLevel::Warn` por cada `LayerKind::Custom` / `GraphOp::CustomOp` y calcula `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`.

#### 3. Remapear pesos entre layouts
`WeightTranslator` compila `ParamSpec` canónicos (`OutIn`, `Oihw`, Q/K/V sin fusionar) en un `WeightRemapPlan` JSON e incrusta un script Python 3 autónomo de remapeo safetensors (`receipt.weight_remap_script`) protegido por `_check_finite(...)` contra `NaN`/`Inf`.

```bash
python -c '
from synop import translate as st
receipt = st.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

#### 4. Certificar equivalencia numérica
`HubOracle::certify_model_hub` inicializa parámetros con `PhiloxRng` (`init_deterministic_params`), ejecuta aritmética de referencia acumulada en `f64` (`execute_canonical_f32`) para `batch_dims=(1, 2, 4)` y corre `NormChecker` + `GradientChecker` (hasta 64 coordenadas por diferencias finitas). Activar `verify_live_torch=True` o invocar `verify_huggingface_live` compila y ejecuta el modelo emitido frente al oráculo de referencia en Rust.

```python
from synop import translate as st

receipt = st.transpile_code(
    flax_nnx_source,
    target="pytorch",
    certify_hub=True,         # PhiloxRng + f64 HubOracle + NormChecker + GradientChecker
    verify_live_torch=True,   # Live PyTorch forward pass vs Rust HubOracle
    batch_dims=(1, 2, 4),
    seed=42,
)
assert receipt.certification["certified"] is True
assert receipt.live_equivalence["all_passed"] is True
assert receipt.live_equivalence["worst_max_abs_err"] < 1e-5
```

> **Guarda de paridad GELU**: `F.gelu(x)` por defecto en PyTorch usa $\operatorname{erf}(x/\sqrt{2})$ exacto, mientras JAX (`approximate=True`) y SynOP usan la aproximación tanh — una brecha de `~2.1e-4` por capa cerca de $x \approx \pm 0.8$ que supera `1e-3` tras 24 capas. Tanto `CodeEmitter` como `RewriteRegistry` emiten explícitamente `F.gelu(x, approximate="tanh")` y `jax.nn.gelu(x, approximate=True)`.

$$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$

#### 5. Emitir 1 o los 7 objetivos (o reescritura AST quirúrgica)
Teja un modelo estático o `config.json` de HF hacia los 7 objetivos a la vez, o reescriba quirúrgicamente código PyTorch dinámico conservando intacta la lógica `if`/`for`/`ModuleList`.

```python
from synop import translate as st

# Static / HF: weave all 7 targets and run live HuggingFace check
woven = st.weave_all_targets(llama_config_json, is_hf_config=True)
hf_check = st.verify_huggingface_live(
    woven["huggingface"].code,
    woven["huggingface"].extra_files["config.json"],
    batch_size=2,
    seq_len=4,
)
assert hf_check["all_finite"] is True

# Dynamic control flow: surgical AST rewrite preserving host logic
rw = st.transpile_code(dynamic_kv_cache_pytorch, target="jax_flax_nnx", mode="auto")
assert rw.mode == "rewrite"
print(rw.diff, rw.warnings, rw.rewrite_log)
synop_rw = st.rewrite_source(dynamic_kv_cache_pytorch, target="synop_python")
```
:::

### Salvaguardas del reescritor quirúrgico (Modo 2)

:::compare
@col bad Error de aliasing in-place en PyTorch
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta.relu_()
    h += delta  # Mutates caller's `x` in place!
```
Sobrescribe entradas residuales / tensores KV en caché, rompe autograd y es ilegal en JAX.

@col good SSA purificado (bucle preservado)
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta = jnn.relu(delta)
    h = h + delta
```
Mantiene intacto el bucle `for` preservando `x` inmutable y puro para JAX.
:::

- **Elevación de RNG con estado**: Reescribe `torch.randn_like(h)` a `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)` e inyecta `rng_key=None` en la firma del método (o emite `sc.randn_like(h, seed=...)` determinista para `synop_python`).
- **Avisos de ramas JAX JIT**: Las condiciones dependientes de datos (`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`) se conservan con anotaciones `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` y entradas en `receipt.warnings`.
- **Python dinámico -> `synop_rust`**: Emite esqueletos estructurales Rust `struct` + `if`/`for` con marcas explícitas `// TODO(synop-hub)` donde las expresiones dinámicas de Python requieren tipos estáticos en Rust.

---

## 3. Invocación del Hub en los 6 lenguajes

`synop-translate` exporta **20 símbolos C99 puros** + **2 PODs de layout fijo** (`SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`) vía `crates/synop-ffi` y **22 ops N-API** vía `crates/synop-node`.

:::tabs group=lang
@tab [py] Python
```python
from synop import translate as st

receipt = st.transpile_hf_config(llama_cfg_json, target="jax_flax_linen", certify_hub=True)
w_flax = st.transpose_2d_f32(w_pytorch_out_in, rows=64, cols=32)
print(receipt.to_markdown())
```

@tab [rs] Rust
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

@tab [ts] TypeScript
```ts
import { translate } from "@synop-rs/synop";

const receipt = translate.SynopTranslateHub.transpileHfConfig(llamaCfg, "jax_flax_nnx");
const wFlax: Float32Array = translate.SynopTranslateHub.transpose2dF32(wTorch, 64, 32);
const rule = translate.SynopTranslateHub.translateSymbolThroughHub("pytorch", "torch.cat", "jax_flax_nnx");
console.log(receipt.weight_entry_count, rule?.target_symbol);
```

@tab [cpp] C++20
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

@tab [cs] C# / Unity
```csharp
using SynOP.Translate;

var receipt = SynopTranslationHub.TranspileHfConfig(llamaCfgJson, "jax_flax_nnx", "TinyLlama");
if (!receipt.IsOk) throw new InvalidOperationException(receipt.Error.Message);
var hwio = SynopTranslationHub.TransposeOihwToHwioF32(oihwWeights, o: 16, i: 3, kh: 3, kw: 3);
```

@tab [java] Java 23 / KMP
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
:::

---

## 4. Referencia técnica

:::details Esquema IR de SynopCanonicalModel y ejemplo JSON
`SynopCanonicalModel` (`crates/synop-translate/src/ir.rs`, `CANONICAL_IR_SCHEMA_VERSION = 1`) serializa y deserializa JSON RFC 8259 estricto mediante `to_json()` / `from_json()` sin dependencias externas.

- **Dialectos y puertos tipados**: `FrameworkDialect` (`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `metadata` y `TensorPort { name, shape, dtype }` (`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`).
- **15 `LayerKind`**: `Linear`, `Embedding`, `Conv2d`, `Dropout`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`, `MlaAttention`, `SsmMamba`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`, `Custom { op_name, attrs }`.
- **20 `GraphOp` SSA puros**: `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **Parámetros y pista de auditoría**: `params: Vec<ParamSpec>` (`OutIn` canónico, `Oihw`, Q/K/V sin fusionar, `ParamRole`: `Weight | Bias | Buffer | TiedAlias`, `tied_to: Option<String>`) y `rewrites: Vec<RewriteRecord>` (`kind`, `location`, `detail`).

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
:::

:::details 11 familias de HuggingFace (20 model_types)
`ingest_hf_config_json(config_json, model_name_override)` (`crates/synop-translate/src/hf_ingest.rs`) analiza JSON en Rust puro (sin `serde_json`), lee bloques anidados `text_config` (Gemma) y `vision_config` (ViT/DINOv2/SigLIP) y expande hasta `DEFAULT_MAX_EXPANDED_LAYERS = 64` bloques. Emitir hacia `target="huggingface"` genera tanto `PretrainedConfig` + `PreTrainedModel` (`receipt.code`) como `receipt.extra_files["config.json"]` para `AutoConfig.from_pretrained(...)`.

| # | Familia | Cadenas `model_type` | Capas canónicas expandidas en `SynopCanonicalModel` |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `Linear` (`lm_head`, `tied_to` opcional) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + metadatos QKV bias / QK-norm] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + metadatos sliding-window + RoPE] + `RmsNorm` + `SwiGluMlp`) + `RmsNorm` final + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (lee `text_config` anidado) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + `RmsNorm` final + `lm_head` atado |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [rangos LoRA KV/Q + dim cabeza RoPE] + `RmsNorm` + `SwiGluMlp` denso o `MoeBlock` disperso) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + `RmsNorm` final + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` final + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | Embedding de parches `Conv2d` (lee `vision_config` anidado) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [no causal] + `LayerNorm` + `GeluMlp`) + `LayerNorm` final |
| 10 | **Whisper** | `whisper` | Tronco de características de audio `Conv2d` de 2 capas + $L \times$ bloques encoder (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + `LayerNorm` final |
| 11 | **Diffusion Transformer** | `dit`, `flux` | Proyección `Linear` de parches/latentes + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [no causal] + `GeluMlp`/`SwiGluMlp`) + proyección final `Linear` |
:::

:::details Permutaciones de layout de WeightTranslator y script de remapeo
`WeightTranslator` (`crates/synop-translate/src/weights.rs`) utiliza aritmética de índices verificada contra desbordamiento para producir `WeightRemapPlan` JSON y scripts autónomos en Python 3 (`numpy` + `safetensors.numpy`) con validación `_check_finite(...)`.

| Variante `WeightTransform` | Frontera de framework | Permutación matemática exacta | Kernel Rust / Python / C99 |
| :--- | :--- | :--- | :--- |
| `Identity` | Copias de mismo layout (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ <-> Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` -> Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` -> PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | `c_attn` / `qkv_proj` fusionado <-> `q_proj`, `k_proj`, `v_proj` separados | Corte / concatenación por filas en `[q_dim + k_dim + v_dim, in_dim]` | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama intercalado `(re0, im0, ...)` -> HuggingFace dividido por mitades | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace dividido por mitades -> Meta Llama intercalado | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | `lm_head.weight` <-> `embed_tokens.weight` atados | Copia el tensor fuente canónico y valida finitud | `TiedAlias { source_key }` |
:::

:::details RewriteRegistry de 58 ops y reglas de proyección
`crates/synop-translate/src/rewriter.rs` define 58 `CanonicalOpKey` en 8 categorías (consultadas por `python/synop/translate/source_rewriter.py`):

| Categoría | Cantidad | Miembros `CanonicalOpKey` |
| :--- | :-: | :--- |
| **Capas / Contenedores** | 10 | `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential` |
| **Activaciones** | 7 | `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax` |
| **Aritmética y elemento a elemento** | 11 | `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip` |
| **Reducciones** | 4 | `sum`, `mean`, `max`, `argmax` |
| **Forma y construcción** | 13 | `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like` |
| **Atención / Contracción** | 2 | `sdpa`, `einsum` |
| **RNG con estado** | 3 | `randn`, `randn_like`, `rand` |
| **Mutaciones in-place** | 8 | `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid` |

Ejemplos de proyecciones de símbolos y argumentos con nombre (`dim<->axis`, `keepdim<->keepdims`, `bias<->use_bias`, `eps<->epsilon`):

| Expresión origen (PyTorch) | Clave SynOP Hub | Proyección `jax_flax_nnx` | Proyección `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |
:::

:::details Matriz de verificación en vivo y límites honestos
| Lenguaje / Objetivo | Crate / Suite | Cobertura verificada |
| :--- | :--- | :--- |
| **Núcleo Rust** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 0 crates externos) |
| **FFI C99 puro** | `crates/synop-ffi` | **5 / 5 PASS** (20 símbolos C99 + `synop_string_free`, PODs de `48B`/`32B` con static-assert) |
| **Python (cero deps + ML en vivo)** | `python/synop/translate` | **102 / 102** `.venv` sin deps PASS + **17 / 17** en vivo con `torch 2.10.0` + `transformers 4.57.6` + ejecución en vivo de kernels Rust SynOP (`max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) para modelos estáticos y dinámicos `if`/`for`/`ModuleList` |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | **80 / 80** pruebas Node 20 PASS (22 ops N-API translate, `tsc --noEmit` estricto) |
| **C99 y C++20** | `cpp/` (CTest) | **14 / 14** CTest PASS (C99 estricto `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` bajo `-fno-exceptions -fno-rtti`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | **43 / 43** xUnit PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` verificado `48B`/`32B`) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | **187 / 187** Gradle JUnit 5 PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

**Límites honestos**:
- **El runtime JAX es opcional**: Los objetivos emitidos `jax_flax_linen`, `jax_flax_nnx` y `jax_pure` pasan `ast.parse` + `compile` y pruebas de transposición de pesos en Rust; la ejecución en vivo requiere tener `jax` y `flax` instalados.
- **Python dinámico -> `synop_rust`**: Los modelos canónicos estáticos emiten structs y funciones forward compilables en Rust; las reescrituras dinámicas emiten esqueletos estructurales `struct` + `if`/`for` con marcas `// TODO(synop-hub)`.
- **Sin descartes silenciosos**: Las capas u ops desconocidas permanecen como `LayerKind::Custom` / `GraphOp::CustomOp`, emiten `SeverityLevel::Warn` y reducen `verification.coverage_pct`.
- **Revisar avisos de JAX JIT**: Inspeccione cada entrada `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` en `receipt.warnings` antes de envolver el código con `@jax.jit`.
:::
