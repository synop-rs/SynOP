# 07 — SynOP Central Hub 트랜스파일러 및 정밀 소스 리라이터 (`synop-translate`)

`synop-translate`(**상호운용 축 1**, `#![forbid(unsafe_code)]`, **외부 크레이트 0개**)는 **7개 방언(dialect)** 전반에 걸쳐 자율적인 크로스 프레임워크 코드 변환, 가중치 레이아웃 변환 및 수치 동치성 인증을 수행하는 **필수 중앙 허브**로 SynOP을 자리매김합니다:

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

취약한 $N \times N$ 쌍별 변환기를 각각 작성하는 대신 **모든 소스가 SynOP Central Hub를 통과**(`N -> SynOP Hub -> N`)하므로, 일관된 정화(purification), 레이아웃 대수 변환 및 수치 검증이 보장됩니다.

---

## 1. 허브 앤 스포크(Hub-and-Spoke) 이중 모드 아키텍처

실제 ML 코드는 두 범주로 나뉩니다. **정적 아키텍처 모델**(설정 기반 LLM/ViT, 잔차 MLP, 표준 블록)과 **동적 호스트 로직 모델**(`if use_cache:`, `for layer in self.layers:`, KV-캐시 슬라이싱, MoE 라우팅, 다중 튜플 반환)입니다.

SynOP은 단일 통합 API(`mode="auto" | "canonical" | "rewrite"`)를 통해 **두 범주를 모두** 처리합니다:

```mermaid
flowchart TD
    SRC["소스 입력<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>또는 HuggingFace config.json"] --> DET{"mode='auto'<br/>동적 제어 흐름 존재?"}

    DET -->|"아니오 (정적 모델 / HF Config)"| CAN["Canonical 모드<br/>AST 수집 / HF 수집 -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>상태 기반 RNG -> PhiloxRng<br/>MaskSafe &amp; 하이퍼파라미터 감사"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng 가중치 + f64 골든 오라클<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV 분할/융합, RoPE 순열"]
    ORA & WT --> EMI["7-타깃 CodeEmitter<br/>(단일 캐노니컬 소스 -> 전체 7개 타깃)"]

    DET -->|"예 (if / for / while / KV-Cache / ModuleList)"| SRW["정밀 AST SourceRewriter<br/>호스트 제어 흐름 및 로직 보존"]
    SRW <-->|"모든 심볼 및 인자 질의"| REG["Rust Hub RewriteRegistry (SSOT)<br/>58개 CanonicalOpKeys<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["변환된 타깃 소스 + Unified Diff<br/>+ 가중치 리맵 스크립트 + JAX JIT 경고"]
```

---

## 2. 모드 1 — 캐노니컬 IR 허브 및 7-타깃 위빙 (`mode="canonical"`)

### 핵심 Rust 컴포넌트 (`crates/synop-translate/src/`)

| 모듈 | 책임 |
| :--- | :--- |
| `ir.rs` | `SynopCanonicalModel` IR(`CANONICAL_IR_SCHEMA_VERSION = 1`), 7개 `FrameworkDialect`, 15종 `LayerKind`(`Linear`, `Embedding`, `RmsNorm`, `LayerNorm`, `GroupNorm`, `Conv2d`, `MultiHeadAttention`, `MlaAttention`, `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `SsmMamba`, `TransformerBlock`, `Dropout`, `Custom`), 20종 SSA `GraphOp`, 제로 의존성 RFC 8259 JSON 왕복 직렬화를 제공합니다. |
| `verifier.rs` | `DialectVerifier::purify_and_verify` — `InPlaceFlagged`(`+=`, `relu_` 등)를 순수 SSA로 자동 정화하고, 비어 있는 `RandomNormal` 키를 `synop_philox_key_*`로 자동 승격하며, 비순환 SSA def-before-use, 하이퍼파라미터 및 `tied_to` 가중치 별칭을 검증하고, `MaskSafe` 전파를 추적하며 모든 `Custom` 연산에 대해 명시적 `Warn`과 `coverage_pct`를 보고합니다. |
| `hf_ingest.rs` | **11개 HuggingFace `config.json` 패밀리**(`llama`, `qwen2`/`qwen3`, `mistral`, `gemma`/`gemma2`/`gemma3`, `deepseek_v2`/`deepseek_v3` MLA+MoE, `mixtral`, `mamba`/`mamba2`, `gpt2`/`gpt_neox`, `vit`/`dinov2`/`siglip`, `whisper`, `dit`/`flux`)를 파싱합니다. |
| `weights.rs` | `WeightTranslator` — 검증된 정밀 텐서 레이아웃 변환(`OutIn <-> InOut`, `OIHW <-> HWIO`, `SplitFusedQkv` / `FuseQkv`, `RopeInterleavedToHalf` / `RopeHalfToInterleaved`, `TiedAlias`), JSON 플랜 내보내기, 그리고 독립 실행 가능한 NumPy/Safetensors 리매핑 스크립트 생성을 담당합니다. |
| `oracle.rs` | `HubOracle` — 결정적 `PhiloxRng` 가중치 초기화, 순수 Rust `f64` 누적 캐노니컬 순전파 실행, `verify_numerical_equivalence`, 그리고 `synop-inspect::NormChecker` + `GradientChecker` 기반의 다중 배치 `certify_model_hub`를 제공합니다. |
| `emitter.rs` | `CodeEmitter` — 검증된 단일 `SynopCanonicalModel`을 **7개 타깃**(`synop_rust`, `synop_python`, `pytorch`, `huggingface` + 동반 `config.json`, `jax_flax_linen`, `jax_flax_nnx`, `jax_pure`) 전체로 투영하며, 프레임워크 간 정확한 수학적 동치성(JAX/SynOP과 일치하는 PyTorch `F.gelu(..., approximate="tanh")` 포함)을 보존합니다. |

### 예제: 단일 모델을 전체 7개 타깃으로 위빙하고 라이브 인증하기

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

## 3. 모드 2 — 하이브리드 정밀 소스 리라이터 (`mode="rewrite"` / `"auto"`)

모델에 동적 호스트 제어 흐름(`if`, `for`, `while`, `ModuleList`, KV-캐시 슬라이싱, MoE 라우팅, dict/tuple 반환)이 포함되어 있으면 `has_dynamic_control_flow(source)`가 `True`를 반환하며, `mode="auto"`는 자동으로 **정밀 AST 소스 리라이터**(`python/synop/translate/source_rewriter.py`)를 가동합니다:

- **Rust SSOT 규칙 엔진 (`crates/synop-translate/src/rewriter.rs`)**: 모든 레이어, 연산, 메서드 및 키워드 인자는 **58개 `CanonicalOpKey`**(`N -> SynOP Canonical -> N`)를 거쳐 변환됩니다.
  - `torch.cat([h, x], dim=-1)` → `synop::op::concat` → JAX `jnp.concatenate([h, x], axis=-1)` / SynOP Python `sc.cat_dim([h, x], dim=-1)`
  - `h.mean(dim=-1, keepdim=True)` → `synop::op::mean` → JAX `jnp.mean(h, axis=-1, keepdims=True)` / SynOP Python `sc.mean_dim(h, dim=-1, keepdim=True)`
  - `nn.Linear(in, out, bias=True)` → `synop::layer::linear` → Flax Linen `nn.Dense(out, use_bias=True)` / Flax NNX `nnx.Linear(in, out, use_bias=True, rngs=rngs)` / SynOP Python `snn.Linear(in, out, bias=True)`
- **루프 내부의 인플레이스 연산 및 RNG 정화**:
  - `for`/`if` 블록 내부의 `h += delta` 및 `delta.relu_()`는 제자리에서 순수 SSA(`h = h + delta`, `delta = jnn.relu(delta)`)로 정화됩니다.
  - 동적 분기 내부의 상태 기반 `torch.randn_like(h)`는 `rng_key, _synop_subkey_1 = jax.random.split(rng_key)` + `jax.random.normal(_synop_subkey_1, h.shape)`(메서드 시그니처에 `rng_key=None` 자동 주입 포함) 또는 SynOP `sc.randn_like(..., seed=...)`로 승격됩니다.
- **JAX JIT 안전성 경고**: `if h.sum() > 0:` 같은 데이터 의존적 조건문은 구조를 보존하되 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 주석을 명시적으로 부착합니다.
- **완전한 감사 추적**: `receipt.diff`(unified patch), `receipt.rewrite_log`, `receipt.warnings` 및 Rust가 생성한 `weight_remap_script`를 반환합니다.

### 예제: 동적 KV-캐시 / 루프 모델 리라이트하기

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

## 4. 검증 범위 및 한계 명시

- **전체 6개 언어 종단 간 라이브 검증 완료**:
  - **Rust**: `synop-translate` **44 / 44 PASS**(`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`) + `synop-ffi` **5 / 5 PASS**(C99 심볼 20개 + `synop_string_free`, 고정 레이아웃 POD 2종 `48B`/`32B`).
  - **Python**: 제로 의존성 `.venv` **102 / 102** PASS + 라이브 `torch 2.10.0` + `transformers 4.57.6` + 라이브 SynOP Rust 커널 실행 **17 / 17** PASS(캐노니컬 정적 모델 및 다중 분기 동적 `if`/`for`/`ModuleList` 모델 모두 `max_abs_err < 1e-5`, `cosine_similarity > 0.999999`).
  - **TypeScript (`@synop-rs/synop`, Node-API v9)**: Node 20 테스트 **80 / 80** PASS(Translate N-API 연산 22개, `tsc --noEmit` strict).
  - **C99 & C++20 (`-fno-exceptions -fno-rtti`)**: CTest **14 / 14** PASS(엄격한 C99 `-pedantic`, `synop_translate_test`, `synop_translate_no_except_test` 포함).
  - **C# / Unity (`netstandard2.1` + `net8.0`)**: xUnit **43 / 43** PASS(`TreatWarningsAsErrors`, `Unsafe.SizeOf`로 `48B`/`32B` 검증).
  - **Java 23 Panama FFM + Kotlin Multiplatform**: Gradle JUnit 5 **187 / 187** PASS(`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS).
- **구문 및 대수 검증 완료 (런타임 선택 사항)**:
  - 생성된 `jax_flax_linen`, `jax_flax_nnx`, `jax_pure` 타깃은 `ast.parse` + `compile` 및 정밀 Rust 가중치 전치 수학(`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV, RoPE)으로 검증되었습니다. 전체 JAX 런타임 실행을 위해서는 Python 환경에 `jax`와 `flax`를 별도로 설치해야 합니다.
- **동적 Python → Rust (`synop_rust`)**:
  - 정적 모델은 컴파일 가능한 완전한 Rust 구조체와 순전파 함수를 출력합니다. 동적 Python 제어 흐름을 `synop_rust`로 리라이트할 때는 구조적 `struct` + `if`/`for` 스켈레톤을 생성하며, Python 표현식에 정적 Rust 타입 어노테이션이 필요한 위치마다 명시적인 `// TODO(synop-hub)` 마커를 남깁니다.
