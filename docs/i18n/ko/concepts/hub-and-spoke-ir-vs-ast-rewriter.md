# 허브 앤 스포크 IR vs 외과적 AST 리라이터

:::tldr
- **해결하는 문제** | PyTorch · HuggingFace · JAX(Flax Linen/NNX/Pure) · SynOP 등 $N = 7$개 방언을 1:1로 직접 변환하려면 $N(N-1) = 42$개의 브리지를 유지해야 합니다. 또한 KV-캐시 분기·MoE 라우팅·`for`/`while` 루프가 섞인 동적 코드를 평탄한 정적 그래프로 강제 변환하면 원본 제어 흐름이 유실됩니다.
- **통합 설계** | `synop-translate`는 모든 변환을 중앙 허브(`2N = 14` 스포크)로 통과시키며, `transpile_code(mode="auto")`가 정적 DAG는 **정식 IR(`SynopCanonicalModel` + `DialectVerifier` + `WeightTranslator` + `HubOracle`)**로, 동적 제어 흐름은 **외과적 `SourceRewriter`(`RewriteRegistry`, `CanonicalOpKey` 58종)**로 자동 분기합니다.
- **런타임·언어 지원** | `synop-translate` 전역 `#![forbid(unsafe_code)]`, 20개 HuggingFace 모델 패밀리(`HfIngest`) 지원, 순수 Rust `f64` 누적 오라클 인증, **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6개 개발용 언어 동등 지원.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **허브 앤 스포크 (Hub-and-Spoke) 변환**: 프레임워크 $A \to B$를 직접 잇지 않고, 모든 입력 방언을 **하나의 중립 중간 표현(Hub: `SynopCanonicalModel`)**으로 올린 뒤 타깃 방언으로 내리는 구조입니다. 방언이 하나 늘어나도 브리지가 $2N$개가 아니라 **2개(인바운드 1 + 아웃바운드 1)**만 추가됩니다.
- **방언 (`FrameworkDialect`)**: 같은 딥러닝 모델을 표현하는 프레임워크별 문법·규약 체계입니다. SynOP은 `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure` 7종을 1급 방언으로 다룹니다.
- **인플레이스 변이 정화 (In-Place Purification)**: PyTorch의 `x.add_(y)`나 `relu_(x)`처럼 기존 텐서 메모리를 덮어쓰는 연산은 함수형(JAX)·SSA 그래프에서 역전파와 충돌합니다. `DialectVerifier`가 이를 새 값을 반환하는 순수 SSA 연산(`purified`)으로 자동 전환합니다.
- **RNG 리프팅 (Stateful RNG Lifting)**: PyTorch의 암묵적 전역 난수 상태(`torch.randn`)를 JAX/SynOP의 명시적 키 전달(`PhiloxRng` / `PRNGKey`) 규약으로 끌어올려 결정론적 재현성을 지키는 변환입니다.
- **외과적 AST 리라이터 (Surgical AST Rewriter)**: 코드 전체를 정적 그래프로 평탄화해 다시 찍어내는 대신, 원본 추상 구문 트리(AST)의 `if`/`for`/`while`/헬퍼 메서드/반환 튜플 구조를 그대로 두고 **프레임워크 심볼과 인자 규약만 국소 치환**하는 방식입니다.

---

## 2. 발생하는 문제와 SynOP의 해결 방향

프레임워크 간 모델 이식이 실제로 깨지는 이유는 크게 3가지입니다.

1. **$O(N^2)$ 브리지 유지보수 폭발**: 7개 방언을 쌍마다 연결하면 42개 변환기가 생기며, 가중치 전치(`OIHW ↔ HWIO`), `fused QKV` 분리, `RoPE` 인터리브/하프 변환 규칙이 쌍마다 중복됩니다.
2. **동적 제어 흐름의 유실**: KV-캐시 분기, MoE 라우팅, `ModuleList` 루프, `tuple`/`dict` 다중 반환이 있는 실제 모델 소스를 순수 정적 DAG로 강제 추적하면 분기 로직이 증발합니다.
3. **수치 불일치 미검증**: 코드 문법이 맞아 보여도 가중치 전치나 인플레이스·RNG 규칙이 하나만 어긋나면 출력이 조용히 틀어집니다.

SynOP은 `synop-translate`의 **이중 경로 + 중앙 오라클 인증**으로 이를 해결합니다.
- **정적 모델 / HuggingFace 설정**: `SynopCanonicalModel` 허브로 올려 `DialectVerifier`(인플레이스 정화·RNG 리프팅) → `WeightTranslator`(`WeightRemapPlan`: `OIHW↔HWIO`, `fused QKV` 분할/병합, `RoPE` 레이아웃 변환) → `HubOracle`(`f64` 누적 `PhiloxRng` 골든 검증)을 단일 파이프라인에서 한 번만 통과시킵니다.
- **동적 제어 흐름 모델**: `has_dynamic_control_flow()`가 분기·루프·컴프리헨션·`ModuleList`·다중 반환을 감지하면 `SourceRewriter`로 넘겨 원본 구조를 보존한 채 Rust `RewriteRegistry`(58개 `CanonicalOpKey` SSOT) 규칙으로 심볼만 치환합니다.

---

## 3. 핵심 구조

:::cards
- **7종 `FrameworkDialect` (`ir.rs`)** | `SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`와 `HfIngest`(20개 HF 모델 패밀리 `config.json` 인제스트) 통합
- **정적 허브 파이프라인 (`verifier.rs`, `weights.rs`, `oracle.rs`)** | `DialectVerifier::purify_and_verify`, `WeightTranslator::build_remap_plan`(전치·QKV 분할·RoPE 변환), `HubOracle::certify_model_hub`(순수 Rust `f64` 누적 + `NormChecker`/`GradientChecker`)
- **외과적 `SourceRewriter` (`rewriter.rs`)** | `if`/`elif`/`else`/`for`/`while`/`ModuleList`/다중 반환을 그대로 보존하고 프레임워크 심볼·키워드 인자(`KwargProjection`)만 58개 `CanonicalOpKey` SSOT로 치환
- **`SynopTranslationHub::weave_all`** | 하나의 정식 모델 또는 HF 설정에서 여러 타깃 방언 코드와 가중치 재매핑 스크립트(`to_python_script`), 검증 영수증(`HubTranslationReceipt`)을 한 번에 생성
:::

```mermaid
flowchart TD
    IN_PT["PyTorch / HuggingFace (20종 config)"]:::copper
    IN_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
    IN_SY["SynOP Python / SynOP Rust"]:::copper
    MODE["mode=auto: has_dynamic_control_flow()"]:::teal
    IR["정적 허브: SynopCanonicalModel"]:::teal
    VER["DialectVerifier: 인플레이스 정화 + RNG 리프팅"]:::teal
    WT["WeightTranslator: OIHW/QKV/RoPE 재매핑"]:::teal
    ORA["HubOracle: f64 골든 오라클 인증"]:::teal
    RW["SourceRewriter + RewriteRegistry (58종 SSOT)"]:::copper
    OUT["7개 타깃 방언 코드 + WeightRemapPlan"]:::slate

    IN_PT --> MODE
    IN_JX --> MODE
    IN_SY --> MODE
    MODE --> IR
    MODE --> RW
    IR --> VER --> WT --> ORA --> OUT
    RW --> OUT
```

---

## 4. 기존 방식과 차이

:::compare
- **1:1 직접 브리지 `N(N-1)` / 강제 평탄화** | `7`개 방언 연결에 `42`개 변환기를 유지하며 새 방언마다 `14`개 브리지를 추가해야 합니다. 동적 분기·루프를 정적 그래프로 강제 평탄화하면 헬퍼 메서드와 제어 흐름이 사라집니다.
- **SynOP 허브 `2N` 스포크 + `mode="auto"`** | `14`개 스포크(`7` 입력 + `7` 출력)만 유지합니다. 정적 DAG는 정식 IR과 `HubOracle` 수치 인증을 거치고, 동적 제어 흐름은 `SourceRewriter`로 원본 AST 구조를 보존합니다.
:::

---

## 5. 실행 흐름과 6개 개발용 언어 매핑

:::steps
1. **모드 판별**: `transpile_code(source, target, mode="auto")`가 `ast.parse(source)` 후 `has_dynamic_control_flow()`로 `If`/`For`/`While`/`IfExp`/`Try`/`ModuleList`/컴프리헨션/다중 반환 존재 여부를 검사합니다.
2. **정적 경로 (`canonical`)**: 동적 제어 흐름이 없으면 `SynopCanonicalModel`로 내려 `DialectVerifier::purify_and_verify()` → `WeightTranslator::build_remap_plan()` → 선택적 `HubOracle::certify_model_hub()`를 실행한 뒤 `CodeEmitter`로 타깃 방언을 출력합니다.
3. **동적 경로 (`rewrite`)**: 동적 제어 흐름이 있으면 `SourceRewriter`가 Rust `RewriteRegistry`에서 `CanonicalOpKey`(58종) 규칙과 인자 매핑을 조회해 원본 AST의 호출·인플레이스 메서드만 치환하고 통합 `diff`·`rewrite_log`를 생성합니다.
4. **영수증 반환**: 두 경로 모두 타깃 코드, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, 경고, 검증 지표를 담은 `MigrationReceipt`를 반환합니다.
5. **6개 개발용 언어 동등 호출**: `SynopTranslationHub`, `HfIngest`, `RewriteRegistry`, `WeightTranslator`, `HubOracle`는 C99 ABI(`synop_c_translate.h`)를 통해 **Rust · Python(`synop.translate`) · TypeScript(`synop-node`) · C99/C++20(`synop/translate.hpp`) · C#/Unity(`SynOP.Translate`) · Java 23(`rs.synop.translate`)** 6개 언어 모두에서 호출할 수 있습니다.
:::

```mermaid
sequenceDiagram
    autonumber
    participant User as 호출자
    participant Facade as transpile_code(mode=auto)
    participant AST as has_dynamic_control_flow
    participant Hub as Rust 허브 (synop-translate)
    participant RW as SourceRewriter

    User->>Facade: transpile_code(source, target, mode=auto)
    Facade->>AST: ast.parse(source)
    alt 정적 DAG
        AST-->>Facade: False (canonical)
        Facade->>Hub: ingest -> purify_and_verify -> build_remap_plan
        opt certify_hub
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: 타깃 코드 + IR JSON + WeightRemapPlan
    else 동적 제어 흐름 감지
        AST-->>Facade: True (rewrite)
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: RewriteRegistry 조회 (58종 CanonicalOpKey)
        Hub-->>RW: TargetRewriteRule + 정화 규칙
        RW-->>Facade: 재작성 코드 + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

---

## 6. 현재 제약과 주의점

- **AST 리라이터의 입력 언어**: `has_dynamic_control_flow()`와 `SourceRewriter`는 현재 **Python AST** 기반 소스 코드를 대상으로 동작합니다. 순수 Rust 모델 코드는 `SynopCanonicalModel` 정식 IR 경로(`emitter.rs`)로 입출력합니다.
- **미등록 커스텀 연산 처리**: `RewriteRegistry` 58개 `CanonicalOpKey`에 없는 사용자 정의 C++/CUDA 커스텀 확장은 자동 치환되지 않으며, 원본 호출을 유지한 채 `MigrationReceipt` 경고 목록에 기록됩니다.
- **`HubOracle` 인증 범위**: 정식 IR 경로에서는 순수 Rust `f64` 누적 기반 `EquivalenceVerifier`/`HubOracle`로 수치 동등성을 직접 인증하지만, 동적 AST 재작성 경로에서는 변환 후 양쪽 프레임워크를 실제로 실행해 출력을 대조해야 합니다.

---

:::details 구현 명세 (`CanonicalOpKey` 58종 및 `synop-translate` 핵심 심볼)

| 분류 | 개수 | 주요 `CanonicalOpKey` 항목 (`rewriter.rs`) |
| :--- | :---: | :--- |
| 레이어 / 컨테이너 | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| 활성화 함수 | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| 산술 및 원소별 연산 | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| 축소 연산 | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| 형상 및 텐서 생성 | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| 어텐션 / 축약 | 2 | `OpSdpa`, `OpEinsum` |
| 상태형 RNG (리프팅) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| 인플레이스 변이 (정화) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **합계** | **58** | `synop::<category>::<name>` SSOT |

| 핵심 심볼 | 모듈 | 역할 및 보장 |
| :--- | :--- | :--- |
| `FrameworkDialect` / `SynopCanonicalModel` | `ir.rs` | 7개 방언 및 방언 중립 정식 IR |
| `HfIngest` | `hf_ingest.rs` | 20개 HuggingFace 모델 패밀리 `config.json` 인제스트 |
| `DialectVerifier` | `verifier.rs` | 인플레이스 SSA 정화, RNG 키 리프팅, IR 불변식 검증 |
| `WeightTranslator` | `weights.rs` | `OIHW↔HWIO`, `fused QKV` 분할/병합, `RoPE` 레이아웃 재매핑 |
| `HubOracle` / `EquivalenceVerifier` | `oracle.rs` | 순수 Rust `f64` 누적 오라클 및 `(rtol, atol)`/코사인 유사도 검증 |
| `RewriteRegistry` | `rewriter.rs` | 58종 `CanonicalOpKey` → 7개 방언 `TargetRewriteRule` SSOT |
| `SynopTranslationHub::weave_all` | `lib.rs` | 단일 소스 → 다중 방언 동시 생성 |
:::
