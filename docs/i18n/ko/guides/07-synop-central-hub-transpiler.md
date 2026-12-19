# 07 — SynOP 센트럴 허브 트랜스파일러 및 정밀 소스 재작성기 (`synop-translate`)

`synop-translate`(**상호운용 축 1**, `#![forbid(unsafe_code)]`, **외부 크레이트 0개**, 프로덕션 경로 `.unwrap()` 0건)는 **SynOP을 필수 중앙 허브**로 삼아 **7개 ML 방언(dialect)** 전반에 걸쳐 자율적 크로스 프레임워크 코드 변환, 양방향 가중치 레이아웃 변환, 그리고 실시간 수치 동치성 인증을 수행합니다.

`synop_rust` · `synop_python` · `pytorch` · `huggingface` · `jax_flax_linen` · `jax_flax_nnx` · `jax_pure`

HuggingFace LLM `config.json`을 JAX Flax NNX로 변환하든, 동적 KV 캐시 분기를 포함한 PyTorch 연구 프로토타입을 SynOP Rust/Python으로 이식하든, 리매핑된 가중치가 프레임워크 간 수치적으로 동일한 활성화를 생성함을 인증하든, 모든 아티팩트는 단일 감사 가능 Rust 허브를 통과합니다.

---

## 1. 왜 허브-앤-스포크(`N -> SynOP -> N`)가 쌍별(`N × N`) 변환기보다 우월한가

단순한 크로스 프레임워크 변환기는 모든 프레임워크 쌍마다 직접 브리지를 작성합니다(`PyTorch -> Flax Linen`, `Flax Linen -> PyTorch`, `PyTorch -> Flax NNX`, `HF -> Pure JAX`, …). 방언이 $N = 7$개일 때 완전 메시 방식은 $N(N - 1) = 42$개의 독립 변환기를 요구합니다.

- **이차적 드리프트**: `PyTorch -> Flax Linen`에서 RoPE 행 순열 버그나 GELU 근사 불일치를 고쳐도 `HF -> Flax NNX`, `Flax NNX -> PyTorch`, `PyTorch -> Pure JAX`는 조용히 어긋난 상태로 남습니다.
- **중복된 안전성 검사**: 인플레이스 변이 탐지, 상태 기반 RNG 승격, 인과 마스크 오염 추적, 4D Conv2d 레이아웃 규칙이 모든 쌍마다 일관성 없이 재구현됩니다.
- **공유 수치 오라클 부재**: 단일 표준 참조 구현이 없으면 쌍별 브리지마다 제각각 임시 동치성 하네스를 만들어야 하며, 두 프레임워크가 공통으로 가진 버그는 탐지되지 않습니다.

SynOP은 $N \times N$ 쌍별 브리지를 **허브-앤-스포크 아키텍처**(단일 Rust 단일 진실 공급원을 중심으로 회전하는 $2N = 14$개 스포크)로 대체합니다.

1. **수집(Ingest)**: 지원하는 모든 소스(Python AST, HuggingFace `config.json`, 또는 표준 IR JSON)를 허브로 수집합니다.
2. **정화, 검증 및 인증**: 순수 Rust 내부(`DialectVerifier` + `WeightTranslator` + `HubOracle`)에서 단 한 번 수행합니다.
3. **투영(Project)**: 정확한 수학적 동치성, 감사 가능한 `MigrationReceipt`, 독립 실행형 safetensors 가중치 리매핑 스크립트와 함께 원하는 타깃 방언(또는 7개 전체)으로 깔끔하게 투영합니다.

### 이중 모드 허브-앤-스포크 아키텍처

실제 ML 코드는 두 가지 뚜렷한 범주로 나뉩니다. **정적 아키텍처 모델**(설정 기반 LLM/ViT, 잔차 MLP, 표준 인코더/디코더 블록)과 **동적 호스트 로직 모델**(`if use_cache:`, `for layer in self.layers:`, `while`, KV 캐시 슬라이싱, MoE 라우팅, 다중 튜플/딕셔너리 반환)입니다. SynOP은 하나의 통합 API(`mode="auto" | "canonical" | "rewrite"`)로 두 범주를 모두 매끄럽게 처리합니다.

```mermaid
flowchart TD
    SRC["소스 입력<br/>PyTorch / HF / Flax Linen / Flax NNX / SynOP .py<br/>또는 HuggingFace config.json"] --> DET{"mode='auto'<br/>동적 제어 흐름 존재?"}

    DET -->|"아니요 (정적 모델 / HF Config)"| CAN["표준 모드 (Canonical Mode)<br/>AST 수집 / HF 수집 -> SynopCanonicalModel IR"]
    CAN --> VER["DialectVerifier<br/>in-place -> SSA<br/>상태 RNG -> PhiloxRng<br/>MaskSafe 및 하이퍼파라미터 감사"]
    VER --> ORA["HubOracle + synop-inspect<br/>PhiloxRng 가중치 + f64 골든 오라클<br/>NormChecker + GradientChecker"]
    VER --> WT["WeightTranslator<br/>OutIn↔InOut, OIHW↔HWIO,<br/>QKV 분할/융합, RoPE 순열"]
    ORA & WT --> EMI["7타깃 CodeEmitter<br/>(단일 표준 소스 -> 7개 타깃 전체)"]

    DET -->|"예 (if / for / while / KV-Cache / ModuleList)"| SRW["정밀 AST SourceRewriter<br/>호스트 제어 흐름 및 로직 보존"]
    SRW <-->|"모든 심볼 및 키워드 인자 질의"| REG["Rust 허브 RewriteRegistry (SSOT)<br/>58개 CanonicalOpKey<br/>N -> SynOP Canonical -> N"]
    SRW --> DIFF["재작성된 타깃 소스 + Unified Diff<br/>+ 가중치 리매핑 스크립트 + JAX JIT 경고"]
```

### 올바른 모드 선택하기

| 모드 | 선택 규칙 | 최적 용도 | 주요 출력물 |
| :--- | :--- | :--- | :--- |
| `mode="auto"` *(기본값)* | `has_dynamic_control_flow(source)` 호출 | 범용 마이그레이션 파이프라인 | `canonical` 또는 `rewrite` 자동 선택 |
| `mode="canonical"` | 명시적 정적 IR 변환 또는 모든 HF `config.json` | 7타깃 동시 생성, `HubOracle` 인증, 실시간 PyTorch/HF 동치성 검증 | 검증된 IR JSON, 타깃 코드, `WeightRemapPlan`, `HubCertificationReport` |
| `mode="rewrite"` | 호스트 Python 제어 흐름을 원문 그대로 보존 | KV 캐시 디코더, `nn.ModuleList` 루프, MoE 게이팅, 튜플/딕셔너리 반환 | 재작성 소스, 통합 `diff`, `rewrite_log`, JAX JIT 경고, 가중치 스크립트 |

---

## 2. 모드 1 — 표준 IR 허브 단계별 심층 분석 (`mode="canonical"`)

### 단계 2.1: `SynopCanonicalModel` IR 해부 (`crates/synop-translate/src/ir.rs`)

모드 1의 중심에는 엄격한 RFC 8259 JSON 왕복 직렬화(`SynopCanonicalModel::to_json()` / `from_json()`)를 지원하는 순수 Rust 무의존성 IR인 `SynopCanonicalModel`(`CANONICAL_IR_SCHEMA_VERSION = 1`)이 자리합니다.

모든 표준 모델은 다섯 개의 구조화된 섹션을 담습니다.
- **방언 및 타입 포트**: `source_dialect`(7종 `FrameworkDialect` 중 하나: `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`), `architecture_family`, 타입 지정 `inputs` 및 `outputs`(`F32 | F16 | BF16 | F64 | I64 | I32 | U32 | Bool` 기반 `TensorPort { name, shape, dtype }`), 그리고 `metadata`.
- **15종 고수준 `LayerKind`** (`layers: Vec<LayerSpec>`):
  - 코어 투영 및 임베딩: `Linear`, `Embedding`, `Conv2d`, `Dropout`
  - 정규화: `RmsNorm`, `LayerNorm`, `GroupNorm`
  - 어텐션 및 시퀀스: `MultiHeadAttention`(MHA/GQA/MQA + RoPE), `MlaAttention`(Multi-Head Latent Attention), `SsmMamba`
  - 피드포워드 및 라우팅: `SwiGluMlp`, `GeluMlp`, `MoeBlock`, `TransformerBlock`
  - 정직한 탈출구: `Custom { op_name, attrs }` (절대 조용히 누락하지 않으며 항상 `DialectVerifier`가 노출함)
- **20종 순수 SSA `GraphOp`** (`nodes: Vec<IrNode>`):
  - `CallLayer`, `Add`, `Sub`, `Mul`, `MatMul`, `Scale`, `Silu`, `Gelu`, `Relu`, `Tanh`, `Sigmoid`, `Softmax`, `LogSoftmax`, `Reshape`, `Transpose`, `CausalMask`, `ResidualAdd`, `RandomNormal`, `InPlaceFlagged`, `CustomOp`.
- **표준 파라미터 목록** (`params: Vec<ParamSpec>`):
  - 모든 파라미터는 SynOP 표준 레이아웃(선형 가중치는 `OutIn` `[out, in]`, Conv2d는 `Oihw` `[O, I, kH, kW]`, 비융합 Q/K/V)으로 정규화되며, `ParamRole`(`Weight | Bias | Buffer | TiedAlias`) 및 선택적 `tied_to: Option<String>` 태그가 붙습니다.
- **정화 감사 추적** (`rewrites: Vec<RewriteRecord>`):
  - 허브가 적용한 모든 자동 정화 내역(`kind`, `location`, `detail`)을 기록합니다.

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

### 단계 2.2: `DialectVerifier` — 자동 정화 및 구조적 감사 (`verifier.rs`)

타깃 코드나 가중치 계획을 방출하기 전에 `DialectVerifier::purify_and_verify(&mut model)`가 일곱 개의 결정론적 패스를 실행하여 `synop-inspect::InspectReport` 기반의 `VerificationReport`를 생성합니다.

1. **인플레이스 변이 정화 (`inplace_to_ssa`)**: PyTorch AST 수집에서 포착된 모든 `GraphOp::InPlaceFlagged`를 자동으로 순수 SSA로 재작성하고 `model.rewrites`에 기록합니다.
   - `+=` / `add_` → `GraphOp::Add`
   - `-=` / `sub_` → `GraphOp::Sub`
   - `*=` / `mul_` → `GraphOp::Mul`
   - `relu_` → `GraphOp::Relu` · `silu_` → `GraphOp::Silu` · `gelu_` → `GraphOp::Gelu` · `tanh_` → `GraphOp::Tanh` · `sigmoid_` → `GraphOp::Sigmoid`
   - 안전하게 정화할 수 없는 미지의 인플레이스 연산은 코드 방출을 차단하는 `SeverityLevel::Critical`(`inplace_unpurifiable`) 소견을 방출합니다.
2. **상태 기반 RNG 승격 (`stateful_rng_to_philox`)**: `prng_key`가 비어 있는 모든 `GraphOp::RandomNormal`을 결정론적 키 스트림(`synop_philox_key_{idx}`)으로 자동 승격하여 JAX 순수성과 프레임워크 간 재현성을 보장합니다.
3. **비순환 SSA 정의-우선-사용(Def-Before-Use)**: 고유한 레이어/노드/입력 ID, 위상 정렬된 정의-우선-사용 순서, 유효한 `CallLayer` 참조를 검증합니다.
4. **하이퍼파라미터 불변식**: 비양수 차원(`dim == 0`), 비유한 또는 비양수 `eps`, 유효하지 않은 GQA 나눗셈(`num_heads % num_kv_heads != 0`), 범위 밖 드롭아웃 확률(`p < 0` 또는 `p >= 1`), 비유한 `Scale::factor`를 거부합니다.
5. **`MaskSafe` 오염 전파**: 후속 노드를 따라 `-inf` 인과 마스크 유입(`GraphOp::CausalMask`)을 추적하고 Softmax 정화(`MaskSafe -> Finite`)를 검증하여 마스킹된 로짓이 하위 유한 레이어로 `-inf`를 누출하지 못하도록 차단합니다.
6. **표준 파라미터 합성 및 `tied_to` 별칭 감사**: 누락된 `ParamSpec`을 표준 레이아웃으로 합성하고 모든 `tied_to` 대상이 `model.params`에 존재하는지 확인합니다.
7. **정직한 `Custom` 연산 경고 및 `coverage_pct`**: 모든 `LayerKind::Custom`과 `GraphOp::CustomOp`는 명시적인 `SeverityLevel::Warn`을 방출하고 `coverage_pct = 100.0 * known_op_count / (known_op_count + custom_op_count)`를 갱신합니다 — 조용한 플레이스홀더는 단 하나도 허용하지 않습니다.

### 단계 2.3: `HfIngest` — 11개 HuggingFace 아키텍처 계열 (20종 `model_type`) (`hf_ingest.rs`)

`ingest_hf_config_json(config_json, model_name_override)`는 순수 Rust(`serde_json` 제로)로 HuggingFace `config.json` 파일을 직접 파싱하고, 중첩된 멀티모달 하위 설정(Gemma의 `text_config`, ViT/DINOv2/SigLIP의 `vision_config`)을 자동으로 읽으며, 최대 `DEFAULT_MAX_EXPANDED_LAYERS = 64`개 블록까지 깔끔하게 전개합니다.

| # | 계열 | `model_type` 문자열 | `SynopCanonicalModel` 내 전개된 표준 레이어 |
| :-: | :--- | :--- | :--- |
| 1 | **Llama** | `llama` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `SwiGluMlp`) + 최종 `RmsNorm` + `Linear` (`lm_head`, 선택적 `tied_to`) |
| 2 | **Qwen** | `qwen2`, `qwen3` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE + QKV 편향 / QK-norm 메타데이터] + `RmsNorm` + `SwiGluMlp`) + 최종 `RmsNorm` + `lm_head` |
| 3 | **Mistral** | `mistral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + 슬라이딩 윈도우 메타데이터 + RoPE] + `RmsNorm` + `SwiGluMlp`) + 최종 `RmsNorm` + `lm_head` |
| 4 | **Gemma** | `gemma`, `gemma2`, `gemma3` | `Embedding` (중첩 `text_config` 읽기) + $L \times$ (`RmsNorm` + `MultiHeadAttention` + `RmsNorm` + `GeluMlp`/`SwiGluMlp`) + 최종 `RmsNorm` + 공유 `lm_head` |
| 5 | **DeepSeek** | `deepseek_v2`, `deepseek_v3` | `Embedding` + $L \times$ (`RmsNorm` + `MlaAttention` [KV/Q LoRA 랭크 + RoPE 헤드 차원] + `RmsNorm` + 밀집 `SwiGluMlp` 또는 희소 `MoeBlock`) + `RmsNorm` + `lm_head` |
| 6 | **Mixtral** | `mixtral` | `Embedding` + $L \times$ (`RmsNorm` + `MultiHeadAttention` [GQA + RoPE] + `RmsNorm` + `MoeBlock` [`num_experts`, `top_k`]) + `RmsNorm` + `lm_head` |
| 7 | **Mamba** | `mamba`, `mamba2` | `Embedding` + $L \times$ (`RmsNorm` + `SsmMamba` [`hidden_size`, `state_size`, `conv_kernel`]) + 최종 `RmsNorm` + `lm_head` |
| 8 | **GPT** | `gpt2`, `gpt_neox` | `Embedding` + $L \times$ (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + 최종 `LayerNorm` + `lm_head` |
| 9 | **Vision Transformer** | `vit`, `dinov2`, `siglip` | `Conv2d` 패치 임베딩 (중첩 `vision_config` 읽기) + $L \times$ (`LayerNorm` + `MultiHeadAttention` [비인과] + `LayerNorm` + `GeluMlp`) + 최종 `LayerNorm` |
| 10 | **Whisper** | `whisper` | 2레이어 `Conv2d` 오디오 피처 스템 + $L \times$ 인코더 블록 (`LayerNorm` + `MultiHeadAttention` + `LayerNorm` + `GeluMlp`) + 최종 `LayerNorm` |
| 11 | **Diffusion Transformer** | `dit`, `flux` | 패치/잠재 `Linear` 투영 + $L \times$ (`LayerNorm`/`RmsNorm` + `MultiHeadAttention` [비인과] + `GeluMlp`/`SwiGluMlp`) + 최종 투영 `Linear` |

`target="huggingface"`로 방출할 때 `CodeEmitter`는 실행 가능한 `PretrainedConfig` + `PreTrainedModel` Python 모듈(`receipt.code`)**과** `AutoConfig.from_pretrained(...)`에 즉시 사용할 수 있는 동반 `receipt.extra_files["config.json"]`을 함께 생성합니다.

### 단계 2.4: `WeightTranslator` — 정확한 양방향 레이아웃 대수 (`weights.rs`)

`SynopCanonicalModel`의 모든 파라미터가 단일 표준 메모리 레이아웃(`OutIn`, `Oihw`, 비융합 Q/K/V)에 존재하므로, `WeightTranslator`는 감사 가능한 `WeightRemapPlan`(JSON)을 구축하고 오버플로 검사 인덱스 수학을 갖춘 **독립 실행형 Python 3 safetensors 리매핑 스크립트**를 생성합니다.

| `WeightTransform` 변형 | 프레임워크 경계 | 정확한 수학적 순열 | Rust / Python / C99 커널 |
| :--- | :--- | :--- | :--- |
| `Identity` | 동일 레이아웃 복사 (`Bias`, `Norm`, `Embedding`) | $W_{\text{dst}} = W_{\text{src}}$ | `copy` |
| `Transpose2d` | PyTorch/SynOP `OutIn` $[O, I]$ ↔ Flax/JAX `InOut` $[I, O]$ | $W_{\text{dst}} = W_{\text{src}}^T$ (`W.T`) | `transpose_2d_f32` |
| `Transpose4dOihwToHwio` | PyTorch/SynOP `OIHW` → Flax/JAX `HWIO` | `W.transpose(2, 3, 1, 0)` ($[O, I, k_H, k_W] \to [k_H, k_W, I, O]$) | `transpose_oihw_to_hwio_f32` |
| `Transpose4dHwioToOihw` | Flax/JAX `HWIO` → PyTorch/SynOP `OIHW` | `W.transpose(3, 2, 0, 1)` ($[k_H, k_W, I, O] \to [O, I, k_H, k_W]$) | `transpose_hwio_to_oihw_f32` |
| `SplitFusedQkv` / `FuseQkv` | 융합 `c_attn` / `qkv_proj` ↔ 분리 `q_proj`, `k_proj`, `v_proj` | `[q_dim + k_dim + v_dim, in_dim]` 축 행 분할 / 행 연결 | `split_fused_qkv_f32` / `fuse_qkv_f32` |
| `RopeInterleavedToHalf` | Meta Llama 인터리브 `(re₀, im₀, …)` → HuggingFace 분할 반쪽 | `w.reshape(H, D//2, 2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_interleaved_to_half_f32` |
| `RopeHalfToInterleaved` | HuggingFace 분할 반쪽 → Meta Llama 인터리브 | `w.reshape(H, 2, D//2, I).transpose(0, 2, 1, 3).reshape(H*D, I)` | `rope_half_to_interleaved_f32` |
| `TiedAlias` | 공유 `lm_head.weight` ↔ `embed_tokens.weight` | 표준 원본 텐서 복사 및 유한성 검증 | `TiedAlias { source_key }` |

#### 생성된 가중치 리매핑 스크립트 실행하기

모든 `MigrationReceipt`에는 `numpy`와 `safetensors.numpy`를 사용하고 대상 체크포인트를 쓰기 전에 `NaN`/`Inf`를 거부하는 내장 `_check_finite(...)` 가드를 갖춘 독립 실행형 Python 3 스크립트 `receipt.weight_remap_script`가 내장되어 있습니다.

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

### 단계 2.5: `HubOracle` 및 실시간 동치성 인증 (`oracle.rs` + `transpiler.py`)

문법만 변환하는 것으로는 부족합니다. 누락된 전치 하나나 어긋난 `eps` 하나가 모델 품질을 조용히 떨어뜨립니다. SynOP은 2단계 검증 파이프라인을 제공합니다.

1. **순수 Rust `HubOracle` (`certify_hub=True`)**:
   - `PhiloxRng`로 모든 표준 파라미터를 결정론적으로 초기화합니다(`init_deterministic_params(model, seed)`).
   - 치명적 유효숫자 상쇄를 제거하기 위해 **`f64` 누산 내적 및 리덕션**(`execute_canonical_f32`)을 사용하여 순수 Rust에서 표준 그래프를 실행합니다.
   - 여러 배치 크기(`batch_dims=(1, 2, 4)`)에 걸쳐 `certify_model_hub`를 실행하며, `synop-inspect::NormChecker`(폭주/소실 파라미터 및 활성화 노름 탐지)와 `synop-inspect::GradientChecker`(최대 64개 좌표 중앙 유한차분 검증)를 호출합니다.
2. **실시간 크로스 프레임워크 실행 (`verify_live_torch=True` / `verify_huggingface_live`)**:
   - `verify_pytorch_equivalence`는 방출된 PyTorch 모듈을 메모리에서 컴파일하고 정확한 `PhiloxRng` 가중치를 로드한 뒤, `batch_dims=(1, 2, 4)`의 결정론적 프로브 입력으로 라이브 PyTorch 모델과 Rust `HubOracle`을 모두 실행하여 `max_abs_err`, `max_rel_err`, `cosine_similarity`, `non_finite_count`를 검증합니다.
   - `verify_huggingface_live`는 방출된 `PretrainedConfig` + `PreTrainedModel` 코드를 컴파일하고 라이브 `transformers` + `torch` 순전파를 실행해 유한 로짓과 정확한 출력 형상을 검증합니다.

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

> **실전 수치 동치성 사례 연구 — PyTorch `F.gelu(x)` (정확한 `erf`) vs `approximate="tanh"` (JAX 및 SynOP)**
>
> GELU 모델을 PyTorch와 JAX/Flax 사이에서 변환할 때마다 악명 높은 침묵 수치 버그가 발생합니다.
> - **PyTorch 기본값** `F.gelu(x)`는 $\operatorname{erf}(x / \sqrt{2})$를 사용하는 정확한 가우시안 CDF를 계산합니다.
> - **JAX 기본값** `jax.nn.gelu(x)`(`approximate=True`)와 **SynOP**은 Hendrycks & Gimpel tanh 근사를 계산합니다.
>   $$\operatorname{GELU}_{\text{tanh}}(x) = \frac{x}{2}\left(1 + \tanh\!\left(\sqrt{\frac{2}{\pi}}\left(x + 0.044715\,x^3\right)\right)\right)$$
>
> $x \approx \pm 0.8$ 부근에서 두 곡선은 **레이어당** `~2.1e-4`만큼 차이 납니다. 24레이어 트랜스포머를 거치면 이 불일치가 `1e-3`을 넘어 누적되어 로짓 동치성이 깨집니다. SynOP은 허브에서 이 불일치를 원천 제거합니다. `CodeEmitter`(모드 1)와 `RewriteRegistry`(모드 2) 모두 PyTorch에는 `F.gelu(x, approximate="tanh")`, JAX/Flax에는 `jax.nn.gelu(x, approximate=True)`를 명시적으로 방출하여 일관되게 `max_abs_err < 1e-5` 및 `cosine_similarity > 0.999999`를 달성합니다.

---

## 3. 모드 2 — 정밀 소스 재작성 단계별 심층 분석 (`mode="rewrite"` / `"auto"`)

### 왜 동적 제어 흐름을 평탄화(Flatten)하면 안 되는가

정적 그래프 트레이싱은 모델에 실제 추론이나 학습 로직이 들어가는 순간 무너집니다.
- 자기회귀 KV 캐시 분기 (`if use_cache:` / `if past_key_value is not None:`)
- `nn.ModuleList` 루프 (`for idx, block in enumerate(self.layers):`)
- 동적 `while` 루프, Mixture-of-Experts 라우팅, 튜플/딕셔너리를 반환하는 헬퍼 메서드 (`return logits, new_cache`)

이를 단일 정적 DAG로 평탄화하면 분기가 사라지거나 한 가지 트레이스 경로만 하드코딩됩니다. `has_dynamic_control_flow(source)`가 이러한 구문을 감지하면 `mode="auto"`는 자동으로 **정밀 AST 소스 재작성기**(`python/synop/translate/source_rewriter.py`)를 가동합니다.

### 58개 연산자 Rust `RewriteRegistry` SSOT (`crates/synop-translate/src/rewriter.rs`)

모드 2에서도 **프레임워크 간 직접 지름길은 일절 허용되지 않습니다**. 모든 AST 레이어, 텐서 연산, 메서드 호출, 키워드 인자는 `N -> CanonicalOpKey -> N` 경로로 Rust의 `RewriteRegistry`를 통과합니다.

- **8개 범주에 걸친 58개 `CanonicalOpKey`**:
  - **10개 레이어 / 컨테이너**: `linear`, `embedding`, `rmsnorm`, `layernorm`, `groupnorm`, `conv2d`, `dropout`, `mha`, `module_list`, `sequential`
  - **7개 활성화**: `silu`, `gelu`, `relu`, `tanh`, `sigmoid`, `softmax`, `log_softmax`
  - **11개 산술 및 원소별 연산**: `add`, `sub`, `mul`, `matmul`, `sqrt`, `rsqrt`, `exp`, `log`, `abs`, `where`, `clip`
  - **4개 리덕션**: `sum`, `mean`, `max`, `argmax`
  - **13개 형상 및 생성**: `concat`, `stack`, `reshape`, `transpose`, `permute`, `squeeze`, `unsqueeze`, `zeros`, `ones`, `full`, `arange`, `zeros_like`, `ones_like`
  - **2개 어텐션 / 축약**: `sdpa`, `einsum`
  - **3개 상태 기반 RNG**: `randn`, `randn_like`, `rand`
  - **8개 인플레이스 변이**: `inplace_add`, `inplace_sub`, `inplace_mul`, `inplace_relu`, `inplace_silu`, `inplace_gelu`, `inplace_tanh`, `inplace_sigmoid`

#### 허브 심볼 및 키워드 인자 투영 (`dim↔axis`, `keepdim↔keepdims`, `bias↔use_bias`, `eps↔epsilon`)

| 소스 표현식 (PyTorch) | SynOP 허브 키 | 투영된 `jax_flax_nnx` | 투영된 `synop_python` |
| :--- | :--- | :--- | :--- |
| `nn.Linear(d, d, bias=True)` | `synop::layer::linear` | `nnx.Linear(d, d, use_bias=True, rngs=rngs)` | `snn.Linear(d, d, bias=True)` |
| `nn.LayerNorm(d, eps=1e-5)` | `synop::layer::layernorm` | `nnx.LayerNorm(d, epsilon=1e-5, rngs=rngs)` | `snn.LayerNorm(d, eps=1e-5)` |
| `torch.cat([h, x], dim=-1)` | `synop::op::concat` | `jnp.concatenate([h, x], axis=-1)` | `sc.cat_dim([h, x], dim=-1)` |
| `h.mean(dim=-1, keepdim=True)` | `synop::op::mean` | `jnp.mean(h, axis=-1, keepdims=True)` | `sc.mean_dim(h, dim=-1, keepdim=True)` |
| `F.gelu(h)` | `synop::op::gelu` | `jnn.gelu(h, approximate=True)` | `sc.gelu(h)` |

> **실전 PyTorch 에일리어싱 함정 사례 연구 — `h = x; h += delta`가 `x`를 조용히 오염시키는 이유**
>
> PyTorch로 흔히 작성하는 잔차 루프를 살펴봅니다.
> ```python
> h = x
> for layer in self.layers:
>     delta = layer(h)
>     delta.relu_()
>     h += delta  # <-- BUG: mutates caller's `x` in place through alias `h`!
> ```
> PyTorch에서 `h = x`는 정확히 동일한 기저 스토리지에 두 번째 이름을 바인딩할 뿐입니다. `h += delta`를 실행하면 호출자의 `x`가 조용히 덮어쓰여 잔차 스킵 연결이나 캐시된 KV 텐서가 망가지거나, `RuntimeError: one of the variables needed for gradient computation has been modified by an inplace operation`이 터집니다. JAX에서는 인플레이스 변이 자체가 원천 금지됩니다.
>
> SynOP의 `SourceRewriter`는 `for` 루프는 건드리지 않으면서 루프 내부의 두 변이를 모두 순수 SSA로 정화합니다.
> ```python
> delta = jnn.relu(delta)
> h = h + delta
> ```
> 이제 `x`는 절대 변이되지 않고 모든 중간 텐서가 불변 SSA가 되어, 재작성된 모듈은 JAX 순수성과 PyTorch 오토그래드 안전성을 동시에 만족합니다.

### 상태 기반 RNG 승격, JAX JIT 경고, Diff 및 `synop_rust` 스켈레톤

- **`jax.random.split` 승격**: 동적 분기나 루프 내부의 `torch.randn_like(h)`는 다음과 같이 재작성됩니다.
  ```python
  rng_key, _synop_subkey_1 = jax.random.split(rng_key)
  noise = jax.random.normal(_synop_subkey_1, h.shape)
  ```
  그리고 `SourceRewriter`가 감싸는 메서드 시그니처에 `rng_key=None`을 자동 주입합니다(`synop_python`에서는 결정론적 `sc.randn_like(h, seed=...)`로 재작성됩니다).
- **JAX JIT 데이터 의존 분기 경고**: JAX/Flax를 타깃으로 할 때 텐서 리덕션을 읽는 조건문(`if h.sum() > 0:`, `mean`, `any`, `all`, `item`, `norm`)은 호스트 로직을 깨뜨리지 않고 그대로 보존하되, 인라인으로 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 주석을 달고 `receipt.warnings`에도 기록합니다.
- **완전한 감사 추적**: 모든 재작성은 `receipt.diff`(표준 unified 패치), `receipt.rewrite_log`(노드별 구조화 규칙 로그), `receipt.warnings`, 그리고 Rust가 생성한 `receipt.weight_remap_script`를 반환합니다.
- **동적 Python → `synop_rust` 구조적 스켈레톤**: 정적 모델은 완전하고 컴파일 가능한 Rust 구조체와 순전파 메서드를 방출합니다. `synop_rust`를 타깃으로 하는 동적 Python 제어 흐름 재작성은 정적 Rust 타입 주석이 필요한 동적 Python 표현식 위치마다 명시적인 `// TODO(synop-hub)` 마커가 포함된 구조적 Rust `struct` + `if`/`for` 스켈레톤을 방출합니다.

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

## 4. 6개 언어 전체에서 `synop-translate` 호출하기

`synop-translate`는 `crates/synop-ffi`(**순수 C99 심볼 20개** + **고정 레이아웃 POD 2개**: `SynopEquivalenceReport` `48B`, `SynopHubCertSummary` `32B`)와 `crates/synop-node`(**N-API 연산 22개**)를 통해 노출되므로, 모든 호스트 언어가 정확히 동일한 Rust 허브를 호출합니다.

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

### 6. Java 23 Panama FFM (`SynopTranslate`) 및 Kotlin Multiplatform (`SynopTranslateKmp`)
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

## 5. 범위, 검증 매트릭스 및 정직한 경계

### 라이브 엔드투엔드 검증 매트릭스

| 언어 / 타깃 | 크레이트 / 스위트 | 검증된 커버리지 |
| :--- | :--- | :--- |
| **Rust 코어** | `crates/synop-translate` | **44 / 44 PASS** (`RUSTFLAGS="-D warnings"`, `#![forbid(unsafe_code)]`, 외부 크레이트 0개) |
| **순수 C99 FFI** | `crates/synop-ffi` | **5 / 5 PASS** (C99 심볼 20개 + `synop_string_free`, `48B`/`32B` 정적 단언 POD) |
| **Python (무의존성 + 라이브 ML)** | `python/synop/translate` | 무의존성 `.venv` **102 / 102** PASS + 라이브 `torch 2.10.0` + `transformers 4.57.6` + 라이브 SynOP Rust 커널 실행 **17 / 17** PASS (표준 정적 모델 및 동적 `if`/`for`/`ModuleList` 모델 모두 `max_abs_err < 1e-5`, `cosine_similarity > 0.999999`) |
| **TypeScript (Node-API v9)** | `@synop-rs/synop` | Node 20 테스트 **80 / 80** PASS (N-API translate 연산 22개, 엄격 `tsc --noEmit`) |
| **C99 & C++20** | `cpp/` (CTest) | CTest **14 / 14** PASS (엄격 C99 `-pedantic`, `synop_translate_test`, `-fno-exceptions -fno-rtti` 기반 `synop_translate_no_except_test`) |
| **C# / Unity** | `csharp/` (`netstandard2.1` + `net8.0`) | xUnit **43 / 43** PASS (`TreatWarningsAsErrors`, `Unsafe.SizeOf`로 `48B`/`32B` 검증) |
| **Java 23 + KMP** | `jvm/synop-java` + `jvm/synop-kmp` | Gradle JUnit 5 **187 / 187** PASS (`javac -Xlint:all -Werror`, `kotlinc allWarningsAsErrors = true`, `androidMain` `kotlinc -Werror` PASS) |

### 정직한 경계 및 실전 팁

- **JAX 런타임 실행은 선택 사항입니다**: 생성된 `jax_flax_linen`, `jax_flax_nnx`, `jax_pure` 타깃은 `ast.parse` + `compile`과 정확한 Rust 가중치 전치 대수(`OutIn <-> InOut`, `OIHW <-> HWIO`, QKV 분할/융합, RoPE 순열)로 검증됩니다. 라이브 JAX 실행을 위해서는 Python 환경에 `jax`와 `flax`를 설치해야 합니다.
- **동적 Python → `synop_rust`**: 정적 표준 모델은 완전하고 컴파일 가능한 Rust 구조체와 순전파 함수를 방출합니다. `synop_rust`를 타깃으로 하는 동적 Python 제어 흐름 재작성은 동적 Python 표현식에 정적 Rust 타입 주석이 필요한 위치마다 명시적인 `// TODO(synop-hub)` 마커가 포함된 구조적 `struct` + `if`/`for` 스켈레톤을 방출합니다.
- **커스텀 연산은 절대 조용히 누락되지 않습니다**: 인식되지 않은 레이어나 연산은 `LayerKind::Custom` / `GraphOp::CustomOp`로 명시적으로 유지되고 `SeverityLevel::Warn`을 방출하며 `verification.coverage_pct`를 정직하게 낮춰 배포 전 모든 공백을 점검할 수 있게 합니다.
- **JAX 배포 전에 항상 `receipt.warnings`를 확인하십시오**: 재작성된 코드를 `@jax.jit`로 감싸기 전에 `# [SynOP-Hub WARN: data-dependent branch -> consider jax.lax.cond]` 주석을 모두 검토하십시오.
