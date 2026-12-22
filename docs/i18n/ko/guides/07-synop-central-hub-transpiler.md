# 07 — SynOP 중앙 허브 트랜스파일러 및 정밀 소스 리라이터 (`synop-translate`)

:::tldr
- **목표** | 단일 순수 Rust 허브를 통해 7개 방언(`synop_rust`, `synop_python`, `pytorch`, `huggingface`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) 간 ML 모델, 가중치, 동적 Python 코드를 변환합니다.
- **순서** | 모드 선택(`auto` / `canonical` / `rewrite`) -> 적재 및 정화(7패스) -> 가중치 재매핑 -> `HubOracle` / 라이브 런타임 인증 -> 1개 또는 7개 타깃 생성.
- **보장** | `#![forbid(unsafe_code)]`, 외부 크레이트 0개, 프로덕션 경로 `.unwrap()` 0개, 라이브 PyTorch/HF 등가성 게이트에서 `max_abs_err < 1e-5` 및 `cosine_similarity > 0.999999`를 보장합니다.
:::

> **먼저 알아둘 용어**: **방언(Dialect)**은 PyTorch·Flax Linen·Flax NNX·순수 JAX 등 각 프레임워크의 모델 작성 문법입니다. **중앙 허브 IR**은 이를 하나의 공통 중간 표현으로 모았다가 원하는 언어로 다시 내보내는 구조이며, 구현체는 `crates/synop-translate/src/{ir,hf_ingest,rewriter,verifier,weights,oracle,emitter}/` 디렉터리 모듈로 깔끔하게 분리되어 있습니다. *(쉬운 개념 입문서: [중앙 허브 IR vs 정밀 AST 재작성기](../concepts/hub-and-spoke-ir-vs-ast-rewriter.html))*

## 1. 허브-앤-스포크 아키텍처 및 모드 선택

`synop-translate`(**상호운용 축 1**)는 $N = 7$개 방언에 필요한 $N(N - 1) = 42$개의 쌍별 브리지를 단일 Rust SSOT를 중심으로 하는 $2N = 14$개 스포크로 대체합니다.

:::compare
@col bad 쌍별 메시 ($N \times N = 42$ 변환기)
- **제곱 비례 드리프트**: `PyTorch -> Flax Linen`에서 RoPE 순열이나 GELU 근사를 고쳐도 `HF -> Flax NNX`와 `PyTorch -> Pure JAX`는 어긋납니다.
- **중복된 안전성 검사**: 인플레이스 SSA 정화, RNG 리프팅, `MaskSafe` 오염 추적, Conv2d 레이아웃 규칙이 쌍마다 달라집니다.
- **공유 오라클 부재**: 정규 기준이 없어 두 프레임워크에 공통으로 존재하는 버그를 잡지 못합니다.

@col good SynOP 허브-앤-스포크 ($2N = 14$ 스포크)
- **단일 검증 패스**: `DialectVerifier`, `WeightTranslator`, `HubOracle`이 순수 Rust에서 한 번만 실행됩니다.
- **정확한 레이아웃 대수**: 모든 파라미터가 타깃 투영 전에 정규 `OutIn` / `Oihw` / 비융합 QKV로 정규화됩니다.
- **감사 가능한 출력**: 모든 변환이 타깃 코드, `MigrationReceipt`, 독립 실행 safetensors 재매핑 스크립트를 함께 반환합니다.
:::

`transpile_code(..., mode="auto")`는 `has_dynamic_control_flow(source)`로 입력을 검사해 정적 그래프는 **정규 IR 허브**로, 동적 Python 제어 흐름(`if`, `for`, `while`, KV 캐시, `nn.ModuleList`)은 **정밀 AST `SourceRewriter`**로 라우팅합니다.

```mermaid
flowchart TD
    SRC["소스 입력<br/>PyTorch / HF / Flax / SynOP"]:::copper --> DET{"mode='auto'<br/>동적 제어 흐름 여부?"}

    subgraph CAN_LANE["모드 1: 정규 IR 허브"]
        CAN["정규 IR 적재<br/>AST / HF -&gt; SynopCanonicalModel"]
        VER["DialectVerifier + WeightTranslator<br/>7 SSA 패스 · 레이아웃 대수"]
        ORA["HubOracle + 7타깃 이미터<br/>f64 골든 · 7개 방언 전체"]
    end

    subgraph SRW_LANE["모드 2: 정밀 AST 리라이터"]
        SRW["정밀 SourceRewriter<br/>if / for / KV 캐시 보존"]
        REG["58연산 RewriteRegistry (SSOT)<br/>N -&gt; CanonicalOpKey -&gt; N"]
        DIFF["재작성 소스 + Diff<br/>JIT 경고 + 가중치 스크립트"]
    end

    REC["MigrationReceipt<br/>코드 · 가중치 계획 · 감사 로그"]:::safe

    DET -->|"정적 / HF Config"| CAN
    CAN --> VER
    VER --> ORA
    ORA --> REC

    DET -->|"동적 호스트 로직"| SRW
    SRW <-->|"심볼 &amp; Kwarg 질의"| REG
    REG --> DIFF
    DIFF --> REC
```

:::compare
@col a 모드 1: 정규 IR 허브
- 정적 Python AST, HuggingFace `config.json`, 정규 IR JSON을 `SynopCanonicalModel`(`schema_version = 1`)로 파싱합니다.
- 7개 `DialectVerifier` 패스, `PhiloxRng` + `f64` `HubOracle` 인증, 1-to-7 타깃 동시 생성(`weave_all_targets`)을 실행합니다.
- 7개 타깃 전체의 컴파일 가능한 코드와 `target="huggingface"`용 동반 `extra_files["config.json"]`을 출력합니다.

@col b 모드 2: 정밀 AST 리라이터
- 호스트의 `if use_cache:`, `for layer in self.layers:`, `while`, MoE 라우팅, 튜플/딕셔너리 반환을 그대로 보존합니다.
- 모든 레이어, 텐서 연산, 메서드, 키워드 인자(`dim<->axis`, `bias<->use_bias`, `eps<->epsilon`)에 대해 Rust의 58연산 `RewriteRegistry`(`N -> CanonicalOpKey -> N`)를 질의합니다.
- 재작성된 소스, 통합 `diff`, `rewrite_log`, JAX JIT 데이터 의존 분기 경고, 가중치 재매핑 스크립트를 출력합니다.
:::

:::cards
@card [DEFAULT] `mode="auto"`
`has_dynamic_control_flow(source)`를 호출해 정적 모델과 HF 설정에는 `canonical`을, 동적 Python 제어 흐름에는 `rewrite`를 자동 선택합니다.

@card [STATIC / CERTIFY] `mode="canonical"`
`SynopCanonicalModel` IR 생성, 7타깃 동시 생성, `HubOracle` `f64` 인증, 라이브 PyTorch / HuggingFace 등가성 검증을 강제 실행합니다.

@card [DYNAMIC AST] `mode="rewrite"`
호스트 Python 제어 흐름을 보존하면서 인플레이스 에일리어싱(`+=`, `relu_`)을 SSA로 정화하고 상태 기반 RNG를 `jax.random.split`이나 결정론적 `sc.randn_like`로 승격합니다.
:::

---

## 2. 정규 인증 실행 순서

모든 모드 1 마이그레이션은 소스 적재부터 순수 Rust 인증, 타깃 코드 생성까지 결정론적 파이프라인을 따릅니다.

```mermaid
sequenceDiagram
    autonumber
    participant Source as 소스 / HF Config
    participant Ingest as 적재기
    participant Verifier as DialectVerifier
    participant Oracle as HubOracle
    participant Weights as WeightTranslator
    participant Emitter as CodeEmitter

    Source->>Ingest: Python AST 또는 config.json
    Ingest->>Verifier: SynopCanonicalModel IR
    Verifier->>Verifier: 7개 패스 (SSA, Philox, MaskSafe)
    Verifier->>Oracle: 검증된 IR + InspectReport
    Oracle->>Oracle: PhiloxRng + f64 골든 + Norm/Grad
    Verifier->>Weights: 정규 ParamSpecs (OutIn / OIHW)
    Weights->>Emitter: WeightRemapPlan + safetensors 스크립트
    Oracle-->>Emitter: HubCertificationReport
    Emitter-->>Source: 타깃 코드 (1 또는 7개) + MigrationReceipt
```

:::steps
#### 1. 소스 또는 HF Config 적재
Python AST(`transpile_code`), HuggingFace `config.json`(`ingest_hf_config_json` — 11개 패밀리 / 20개 `model_type` 및 중첩 `text_config` / `vision_config` 지원), 기존 IR JSON(`SynopCanonicalModel::from_json`)을 하나의 정규 그래프로 파싱합니다.

#### 2. 정화 및 검증 (결정론적 7패스)
`DialectVerifier::purify_and_verify(&mut model)`이 `synop-inspect::InspectReport` 기반 `VerificationReport`를 생성합니다.
1. **`inplace_to_ssa`**: `+=`/`add_`, `-=`/`sub_`, `*=`/`mul_`, `relu_`, `silu_`, `gelu_`, `tanh_`, `sigmoid_`를 순수 SSA 노드로 재작성합니다. 미지원 인플레이스 연산은 `SeverityLevel::Critical`(`inplace_unpurifiable`)을 발행하고 생성을 차단합니다.
2. **`stateful_rng_to_philox`**: `prng_key`가 비어 있는 `GraphOp::RandomNormal` 노드를 결정론적 `synop_philox_key_{idx}` 스트림으로 승격합니다.
3. **비순환 SSA 정의-선행 검사**: 고유한 레이어/노드/입력 ID, 위상 순서, 유효한 `CallLayer` 대상을 검증합니다.
4. **하이퍼파라미터 불변량**: `dim == 0`, 비유한/비양수 `eps`, `num_heads % num_kv_heads != 0`, 드롭아웃 `p < 0` 또는 `p >= 1`, 비유한 `Scale::factor`를 거부합니다.
5. **`MaskSafe` 오염 전파**: `GraphOp::CausalMask`에서 유입된 `-inf`를 추적하고 Softmax 정화(`MaskSafe -> Finite`)를 강제합니다.
6. **파라미터 합성 및 `tied_to` 감사**: 정규 `ParamSpec`을 합성하고 모든 `tied_to` 별칭이 `model.params`에 존재하는지 검증합니다.
7. **정직한 `Custom` 연산 집계**: `LayerKind::Custom` / `GraphOp::CustomOp`에 `SeverityLevel::Warn`을 발행하고 `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`를 산출합니다.

#### 3. 레이아웃 간 가중치 재매핑
`WeightTranslator`는 정규 `ParamSpec`(`OutIn`, `Oihw`, 비융합 Q/K/V)을 JSON `WeightRemapPlan`으로 컴파일하고 `NaN`/`Inf`를 `_check_finite(...)`로 검증하는 독립 Python 3 safetensors 재매핑 스크립트(`receipt.weight_remap_script`)를 내장합니다.

```bash
python -c '
from synop import translate
receipt = translate.transpile_hf_config(open("config.json").read(), target="jax_flax_nnx")
open("remap_to_flax.py", "w").write(receipt.weight_remap_script)
'
python remap_to_flax.py model_pytorch.safetensors model_flax_nnx.safetensors
```

#### 4. 수치 등가성 인증
`HubOracle::certify_model_hub`는 `PhiloxRng`(`init_deterministic_params`)로 파라미터를 초기화하고 `batch_dims=(1, 2, 4)` 전반에서 `f64` 누적 기준 연산(`execute_canonical_f32`)과 `NormChecker` + `GradientChecker`(최대 64개 유한 차분 좌표)를 실행합니다. `verify_live_torch=True`를 켜거나 `verify_huggingface_live`를 호출하면 생성된 모델을 컴파일·실행해 Rust 골든 오라클과 직접 비교합니다.

```python
from synop import translate

receipt = translate.transpile_code(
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

> **GELU 동등성 가드**: PyTorch 기본 `F.gelu(x)`는 정확한 $\operatorname{erf}(x/\sqrt{2})$를 쓰지만 JAX(`approximate=True`)와 SynOP은 tanh 근사를 사용합니다. $x \approx \pm 0.8$ 부근의 레이어당 `~2.1e-4` 오차가 24개 레이어를 지나면 `1e-3`을 넘기므로 `CodeEmitter`와 `RewriteRegistry` 모두 `F.gelu(x, approximate="tanh")`와 `jax.nn.gelu(x, approximate=True)`를 명시적으로 생성합니다.

$$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$

#### 5. 1개 또는 7개 타깃 생성 (또는 정밀 AST 재작성)
단일 정적 모델이나 HF `config.json`을 7개 타깃 전체로 한 번에 생성하거나 `if`/`for`/`ModuleList` 로직을 유지한 채 동적 PyTorch 코드를 정밀 재작성합니다.

```python
from synop import translate

# Static / HF: weave all 7 targets and run live HuggingFace check
woven = translate.weave_all_targets(llama_config_json, is_hf_config=True)
hf_check = translate.verify_huggingface_live(
    woven["huggingface"].code,
    woven["huggingface"].extra_files["config.json"],
    batch_size=2,
    seq_len=4,
)
assert hf_check["all_finite"] is True

# Dynamic control flow: surgical AST rewrite preserving host logic
rw = translate.transpile_code(dynamic_kv_cache_pytorch, target="jax_flax_nnx", mode="auto")
assert rw.mode == "rewrite"
print(rw.diff, rw.warnings, rw.rewrite_log)
synop_rw = translate.rewrite_source(dynamic_kv_cache_pytorch, target="synop_python")
```
:::

### 정밀 리라이터 안전장치 (모드 2)

:::compare
@col bad PyTorch 인플레이스 에일리어싱 버그
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta.relu_()
    h += delta  # Mutates caller's `x` in place!
```
잔차 입력과 캐시된 KV 텐서를 덮어써 자동미분을 깨뜨리며 JAX에서는 문법적으로 허용되지 않습니다.

@col good 정화된 SSA (루프 보존)
```python
h = x
for layer in self.layers:
    delta = layer(h)
    delta = jnn.relu(delta)
    h = h + delta
```
`for` 루프 구조를 유지하면서 `x`의 불변성과 JAX 순수성을 지킵니다.
:::

- **상태 기반 RNG 승격**: `torch.randn_like(h)`를 `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)`로 변환하고 메서드 시그니처에 `rng_key=None`을 주입합니다(`synop_python`에는 결정론적 `sc.randn_like(h, seed=...)` 생성).
- **JAX JIT 분기 경고**: 데이터 의존 조건문(`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`)은 원형을 유지하되 인라인 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 주석과 `receipt.warnings` 항목을 기록합니다.
- **동적 Python -> `synop_rust`**: 동적 Python 표현식에 정적 Rust 타입이 필요한 위치에 명시적 `// TODO(synop-hub)` 마커를 붙여 구조적 Rust `struct` + `if`/`for` 스켈레톤을 생성합니다.

---

## 3. 6개 언어 전체에서 허브 호출

`synop-translate`는 `crates/synop-ffi`를 통해 **순수 C99 심볼 20개**와 **고정 레이아웃 POD 2개**(`SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`)를, `crates/synop-node`를 통해 **22개 N-API 연산**을 노출합니다.

:::tabs group=lang
@tab [py] Python
```python
from synop import translate

receipt = translate.transpile_hf_config(llama_cfg_json, target="jax_flax_linen", certify_hub=True)
w_flax = translate.transpose_2d_f32(w_pytorch_out_in, rows=64, cols=32)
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

## 4. 상세 참조

:::details SynopCanonicalModel IR 스키마 및 JSON 예시
`SynopCanonicalModel`(`crates/synop-translate/src/ir.rs`, `CANONICAL_IR_SCHEMA_VERSION = 1`)은 외부 의존성 없이 `to_json()` / `from_json()`으로 엄격한 RFC 8259 JSON을 왕복 직렬화합니다.

- **방언 및 타입 포트**: `FrameworkDialect`(`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, `metadata`, `TensorPort { name, shape, dtype }` (`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool`).
- **15종 `LayerKind`**: `Linear`, `Embedding`, `Conv2d`, `Dropout`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `MultiHeadAttention`, `MlaAttention`, `SsmMamba`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`, `Custom { op_name, attrs }`.
- **20종 순수 SSA `GraphOp`**: `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **파라미터 및 감사 이력**: `params: Vec<ParamSpec>`(정규 `OutIn`, `Oihw`, 비융합 Q/K/V, `ParamRole`: `Weight | Bias | Buffer | TiedAlias`, `tied_to: Option<String>`) 및 `rewrites: Vec<RewriteRecord>`(`kind`, `location`, `detail`).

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

:::details 11개 HuggingFace 패밀리 (20개 model_type)
`ingest_hf_config_json(config_json, model_name_override)`(`crates/synop-translate/src/hf_ingest.rs`)는 순수 Rust(`serde_json` 미사용)로 JSON을 파싱하고 중첩 `text_config`(Gemma)와 `vision_config`(ViT/DINOv2/SigLIP)를 읽어 최대 `DEFAULT_MAX_EXPANDED_LAYERS = 64`개 블록을 전개합니다. `target="huggingface"`로 출력하면 `PretrainedConfig` + `PreTrainedModel`(`receipt.code`)과 `AutoConfig.from_pretrained(...)`용 `receipt.extra_files["config.json"]`을 함께 생성합니다.

| # | 패밀리 | `model_type` 문자열 | `SynopCanonicalModel` 내 전개된 정규 레이어 |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + 최종 `RmsNorm` + `Linear` (`lm_head`, 선택적 `tied_to`) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV 편향 / QK-norm 메타데이터] + `RmsNorm` + `SwiGluMlp`) + 최종 `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + 슬라이딩 윈도우 메타데이터 + RoPE] + `RmsNorm` + `SwiGluMlp`) + 최종 `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (중첩 `text_config` 판독) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + 최종 `RmsNorm` + 공유 `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [KV/Q LoRA 랭크 + RoPE 헤드 차원] + `RmsNorm` + 밀집 `SwiGluMlp` 또는 희소 `MoeBlock`) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + 최종 `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + 최종 `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | `Conv2d` 패치 임베딩 (중첩 `vision_config` 판독) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [비인과] + `LayerNorm` + `GeluMlp`) + 최종 `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2레이어 `Conv2d` 오디오 피처 스템 + $L \times$ 인코더 블록 (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + 최종 `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`, `flux` | 패치/잠재 `Linear` 투영 + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [비인과] + `GeluMlp`/`SwiGluMlp`) + 최종 투영 `Linear` |
:::

:::details WeightTranslator 레이아웃 순열 및 재매핑 스크립트
`WeightTranslator`(`crates/synop-translate/src/weights.rs`)는 오버플로 검사 인덱스 연산으로 `WeightRemapPlan` JSON과 `_check_finite(...)` 검증이 포함된 독립 Python 3(`numpy` + `safetensors.numpy`) 재매핑 스크립트를 생성합니다.

| `WeightTransform` 변형 | 프레임워크 경계 | 정확한 수학 순열 | Rust / Python / C99 커널 |
| :--- | :--- | :--- | :--- |
| `Identity` | 동일 레이아웃 복사 (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ <-> Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` -> Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` -> PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | 융합 `c_attn` / `qkv_proj` <-> 분리 `q_proj`, `k_proj`, `v_proj` | `[q_dim + k_dim + v_dim, in_dim]` 기준 행 분할 / 행 결합 | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama 교차 `(re0, im0, ...)` -> HuggingFace 분할 절반 | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace 분할 절반 -> Meta Llama 교차 | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | 공유 `lm_head.weight` <-> `embed_tokens.weight` | 정규 원본 텐서 복사 및 유한성 검증 | `TiedAlias { source_key }` |
:::

:::details 58연산 RewriteRegistry 및 투영 규칙
`crates/synop-translate/src/rewriter.rs`는 8개 범주에 걸쳐 58개 `CanonicalOpKey`를 정의합니다(`python/synop/translate/source_rewriter.py`가 질의).

| 범주 | 개수 | `CanonicalOpKey` 구성원 |
| :--- | :-: | :--- |
| **레이어 / 컨테이너** | 10 | `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential` |
| **활성화 함수** | 7 | `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax` |
| **산술 및 원소별 연산** | 11 | `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip` |
| **축약 연산** | 4 | `sum`, `mean`, `max`, `argmax` |
| **형상 및 생성** | 13 | `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like` |
| **어텐션 / 축약곱** | 2 | `sdpa`, `einsum` |
| **상태 기반 RNG** | 3 | `randn`, `randn_like`, `rand` |
| **인플레이스 변경** | 8 | `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid` |

주요 심볼 및 키워드 인자 투영 예시(`dim<->axis`, `keepdim<->keepdims`, `bias<->use_bias`, `eps<->epsilon`):

| 원본 표현식 (PyTorch) | SynOP 허브 키 | 투영된 `jax_flax_nnx` | 투영된 `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |
:::

:::details 라이브 검증 매트릭스 및 정직한 경계
| 언어 / 타깃 | 크레이트 / 스위트 | 검증 범위 |
| :--- | :--- | :--- |
| **Rust 코어** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 외부 크레이트 0) |
| **순수 C99 FFI** | `crates/synop-ffi` | **5 / 5 PASS** (C99 심볼 20개 + `synop_string_free`, `48B`/`32B` 정적 크기 검증 POD) |
| **Python (무의존성 + 라이브 ML)** | `python/synop/translate` | 무의존성 `.venv` **102 / 102** PASS + 라이브 `torch 2.10.0` + `transformers 4.57.6` + 라이브 SynOP Rust 커널 실행 **17 / 17** PASS (정적 및 동적 `if`/`for`/`ModuleList` 모델에서 `max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | Node 20 테스트 **80 / 80** PASS (22개 N-API translate 연산, 엄격 `tsc --noEmit`) |
| **C99 및 C++20** | `cpp/` (CTest) | CTest **14 / 14** PASS (엄격 C99 `-pedantic`, `synop_translate_test`, `-fno-exceptions -fno-rtti` 환경 `synop_translate_no_except_test`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | xUnit **43 / 43** PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf` `48B`/`32B` 검증) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | Gradle JUnit 5 **187 / 187** PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

**정직한 경계**:
- **JAX 런타임은 선택 사항**: 생성된 `jax_flax_linen`, `jax_flax_nnx`, `jax_pure` 타깃은 `ast.parse` + `compile`과 Rust 가중치 전치 테스트를 통과하며, 실제 실행에는 `jax`와 `flax` 설치가 필요합니다.
- **동적 Python -> `synop_rust`**: 정적 정규 모델은 컴파일 가능한 Rust 구조체와 순전파 함수를 생성하며, 동적 리라이트는 `// TODO(synop-hub)` 마커가 포함된 구조적 `struct` + `if`/`for` 스켈레톤을 생성합니다.
- **무음 누락 금지**: 알 수 없는 레이어나 연산은 `LayerKind::Custom` / `GraphOp::CustomOp`로 남아 `SeverityLevel::Warn`을 발행하고 `verification.coverage_pct`를 낮춥니다.
- **JAX JIT 경고 점검**: `@jax.jit`으로 감싸기 전에 `receipt.warnings`의 모든 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 항목을 검토합니다.
:::
