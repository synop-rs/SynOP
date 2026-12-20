# 허브 앤 스포크 IR vs 외과적 AST 리라이터

:::tldr
- **목표** | $N(N-1) = 42$개의 취약한 프레임워크 간 1:1 브리지를 $2N = 14$개 SynOP 허브 스포크로 대체하면서 동적 제어 흐름을 온전히 보존합니다.
- **파이프라인** | `transpile_code(mode="auto")` -> `has_dynamic_control_flow()` -> 정적 정식 IR(`DialectVerifier` + `WeightTranslator` + `HubOracle`) 또는 외과적 `SourceRewriter`(`RewriteRegistry`, `CanonicalOpKey` 58종).
- **보장** | `synop-translate` 전역 `#![forbid(unsafe_code)]`, 인플레이스·RNG 묵시 손상 0건, 7개 `FrameworkDialect` 전역 단일 진실 공급원(SSOT) 심볼 매핑.
:::

---

## 1. 왜 `N -> SynOP -> N`이 1:1 브리지보다 유리한가

`PyTorch`, `HuggingFace`, `JAX/Flax Linen`, `JAX/Flax NNX`, `Pure JAX`, `SynOP Python`, `SynOP Rust`를 직접 연결하려면 $N = 7$ 기준 $N(N-1) = 42$개의 개별 변환기가 필요합니다. 새 연산, 레이아웃 규칙, RNG 규약이 생길 때마다 유지보수 비용이 행렬 전체로 곱해집니다.

SynOP은 모든 변환을 하나의 정식 허브(`2N = 14` 스포크)로 통과시킵니다. 각 방언은 허브로 들어오는 인제스트와 허브에서 나가는 에미션만 구현합니다.

:::cards
@card [허브 방언] `FrameworkDialect` 7종 (`ir.rs`)
`SynopRust`, `SynopPython`, `PyTorch`, `HuggingFace`, `JaxFlaxLinen`, `JaxFlaxNnx`, `JaxPure`를 통합합니다. 8번째 방언을 추가해도 14개 브리지 대신 2개 스포크만 늘어납니다.

@card [정적 경로] 정식 IR (`verifier.rs`, `weights.rs`, `oracle.rs`)
순수 순전파 그래프를 `SynopCanonicalModel`로 내립니다. `DialectVerifier`가 인플레이스 정화와 RNG 분리를 수행하고, `WeightTranslator`가 레이아웃 재매핑을, `HubOracle`이 `f64` 누적 CPU 인증을 실행합니다.

@card [동적 경로] 외과적 `SourceRewriter` (`rewriter.rs`, `source_rewriter.py`)
원본 AST의 `if`/`elif`/`else`, `for`, `while`, `ModuleList`, KV-캐시 분기, `tuple`/`dict` 반환을 그대로 보존합니다. 프레임워크 심볼만 Rust `RewriteRegistry` SSOT를 통해 치환합니다.

@card [레지스트리] `CanonicalOpKey` 58종 (`rewriter.rs`)
레이어, 활성화, 산술, 축소, 형상, `OpSdpa`/`OpEinsum`, 상태형 RNG(`OpRandn`/`OpRand`), 인플레이스 변이(`InPlaceAdd`..`InPlaceSigmoid`)를 안정적인 `synop::<category>::<name>` 키로 관리합니다.
:::

```mermaid
flowchart TD
    subgraph IN["입력 방언 (N = 7 인바운드 스포크)"]
        SRC_PT["PyTorch / HuggingFace"]:::copper
        SRC_JX["Flax Linen / Flax NNX / Pure JAX"]:::copper
        SRC_SY["SynOP Python / SynOP Rust"]:::copper
    end

    subgraph HUB["SynOP 중앙 허브 (synop-translate)"]
        MODE{"mode=&quot;auto&quot;<br/>has_dynamic_control_flow()"}:::teal
        IR["정적 정식 IR<br/>SynopCanonicalModel"]:::teal
        VER["DialectVerifier<br/>인플레이스 정화 + RNG 리프팅"]:::teal
        WT["WeightTranslator<br/>정밀 레이아웃 재매핑 계획"]:::teal
        ORA["HubOracle<br/>PhiloxRng + f64 골든 인증"]:::teal
        RW["SourceRewriter + RewriteRegistry<br/>58개 CanonicalOpKey 규칙"]:::copper
    end

    subgraph OUT["출력 방언 (N = 7 아웃바운드 스포크)"]
        TGT["7개 FrameworkDialect 타깃<br/>+ 가중치 재매핑 스크립트"]:::teal
    end

    SRC_PT --> MODE
    SRC_JX --> MODE
    SRC_SY --> MODE

    MODE -->|"False (정적 DAG)"| IR
    IR --> VER --> WT --> ORA --> TGT
    MODE -->|"True (if/for/while/ModuleList)"| RW --> TGT
```

---

## 2. 1:1 브리지 vs 허브 앤 스포크 `mode="auto"`

직접 `A -> B` 변환기는 브로드캐스팅, 가중치 전치, PRNG 전달 규칙을 모든 쌍에 중복 구현합니다. 게다가 KV-캐시 분기나 MoE 라우팅이 있는 동적 모델을 평탄한 정적 그래프로 강제 변환하면 호스트 제어 흐름이 유실됩니다.

`mode="auto"`는 진입점에서 두 문제를 분리합니다. 정적 모듈은 정식 IR로 내려 전체 SSA 검증과 오라클 실행을 거치고, 동적 모듈은 제어 흐름을 유지하는 외과적 AST 치환을 수행합니다.

:::compare
@col bad 1:1 브리지 `N(N-1)` / 강제 평탄화
- `7`개 방언 연결에 `42`개 변환기를 유지해야 하며 새 방언마다 `14`개 브리지가 추가됩니다.
- 인플레이스 변이 수정, RNG 키 전달, 레이아웃 전치가 방언 쌍마다 중복됩니다.
- `if`/`for`/`while`이나 MoE 라우팅을 정적 DAG로 평탄화하면 분기 구조와 헬퍼 메서드가 사라집니다.
- 프레임워크 간 수치 동등성을 검증할 단일 정식 골든 기준이 없습니다.

@col good SynOP 허브 `2N` 스포크 + `mode="auto"`
- 단일 `SynopCanonicalModel`과 `RewriteRegistry` 아래 `14`개 스포크(`7` 입력 + `7` 출력)만 유지합니다.
- `DialectVerifier::purify_and_verify`가 인플레이스 정화와 RNG 리프팅을 허브에서 한 번만 수행합니다.
- `has_dynamic_control_flow`가 복잡한 AST(`if`, `for`, `while`, `ModuleList`, 다중 반환)를 `SourceRewriter`로 보냅니다.
- `HubOracle::certify_model_hub`가 순수 Rust `f64` 누적으로 `NormChecker`와 `GradientChecker` 인증을 실행합니다.
:::

---

## 3. `mode="auto"`의 분기 실행 절차

`transpile_code`는 파이썬 소스 AST를 파싱하고 `has_dynamic_control_flow`로 검사합니다. `If`, `For`, `While`, `IfExp`, `Try`, `Break`, `Continue`, 컴프리헨션, `ModuleList`/`Sequential`, 또는 `tuple`/`dict`/`list` 반환이 하나라도 있으면 `rewrite` 경로를 선택합니다.

해당 패턴이 없으면 `canonical` 경로를 택해 `SynopCanonicalModel` JSON으로 내린 뒤 Rust 허브 파이프라인을 실행합니다. 호출자는 `mode="canonical"` 또는 `mode="rewrite"`로 경로를 직접 고정할 수도 있습니다.

```mermaid
sequenceDiagram
    autonumber
    participant User as 호출자
    participant Facade as transpile_code(mode="auto")
    participant AST as has_dynamic_control_flow()
    participant Hub as Rust 허브 (synop-translate)
    participant RW as SourceRewriter (AST)

    User->>Facade: transpile_code(source, target, mode="auto")
    Facade->>AST: ast.parse(source)
    alt 정적 DAG (동적 제어 흐름 없음)
        AST-->>Facade: False -&gt; selected_mode = "canonical"
        Facade->>Hub: ingest_python_source_json() -&gt; transpile_ir_json()
        Hub->>Hub: DialectVerifier::purify_and_verify()
        Hub->>Hub: WeightTranslator::build_remap_plan()
        opt certify_hub = True
            Hub->>Hub: HubOracle::certify_model_hub()
        end
        Hub-->>Facade: 타깃 코드 + IR JSON + WeightRemapPlan
    else 동적 제어 흐름 감지
        AST-->>Facade: True -&gt; selected_mode = "rewrite"
        Facade->>RW: rewrite_source(source, target)
        RW->>Hub: RewriteRegistry 조회 (CanonicalOpKey 58종)
        Hub-->>RW: TargetRewriteRule + 인자 + 정화 규칙
        RW-->>Facade: 재작성 코드 + diff + rewrite_log
    end
    Facade-->>User: MigrationReceipt
```

:::steps
#### 1. 소스 제어 흐름 파싱 및 분류
`transpile_code`는 `"auto"`, `"canonical"`, `"rewrite"` 모드를 받습니다. `"auto"` 모드에서는 `has_dynamic_control_flow(source)`가 `ast.parse(source)`를 순회해 분기, 루프, 컴프리헨션, 컨테이너 모듈, 다중 반환을 판별합니다.

#### 2. 정적 경로: `SynopCanonicalModel` 변환
정적 모듈은 `ingest_python_source_json`을 호출하고 정식 JSON 그래프를 `_core_translate.transpile_ir_json`에 전달합니다. 모든 연산과 형상이 방언 중립 IR 하나에 모입니다.

#### 3. 정화, 가중치 재매핑 및 인증
`DialectVerifier::purify_and_verify`가 `GraphOp::InPlaceFlagged` 노드를 순수 SSA로 변환하고 상태형 RNG를 끌어올립니다. `WeightTranslator::build_remap_plan`이 형상 검증 전치와 키 매핑을 만들고, `HubOracle`이 `PhiloxRng` 초기화로 출력을 인증합니다.

#### 4. 동적 경로: `RewriteRegistry` 기반 외과적 AST 치환
동적 모듈은 `SourceRewriter`를 거치며 호스트 제어 흐름, 클래스 메서드, 반환 튜플을 그대로 남깁니다. 각 프레임워크 호출이나 인플레이스 텐서 메서드는 Rust `RewriteRegistry`의 `CanonicalOpKey`로 해석된 뒤 타깃 방언 호출로 출력됩니다.

#### 5. 통합 `MigrationReceipt` 반환
두 경로 모두 타깃 코드, `syntax_valid`, `weight_plan_json`, `weight_remap_script`, 경고, 검증 메타데이터를 담은 `MigrationReceipt`를 반환합니다. 재작성 경로는 통합 `diff`와 위치별 `rewrite_log`를 추가로 기록합니다.
:::

---

## 4. `RewriteRegistry` 분류 및 핵심 심볼

:::details `CanonicalOpKey` 58종 분류 (`crates/synop-translate/src/rewriter.rs`)
| 분류 | 개수 | 주요 `CanonicalOpKey` 항목 |
| :--- | :--- | :--- |
| 레이어 / 컨테이너 | 10 | `LayerLinear`, `LayerEmbedding`, `LayerRmsNorm`, `LayerLayerNorm`, `LayerGroupNorm`, `LayerConv2d`, `LayerDropout`, `LayerMultiHeadAttention`, `LayerModuleList`, `LayerSequential` |
| 활성화 함수 | 7 | `OpSilu`, `OpGelu`, `OpRelu`, `OpTanh`, `OpSigmoid`, `OpSoftmax`, `OpLogSoftmax` |
| 산술 및 원소별 연산 | 11 | `OpAdd`, `OpSub`, `OpMul`, `OpMatMul`, `OpSqrt`, `OpRsqrt`, `OpExp`, `OpLog`, `OpAbs`, `OpWhere`, `OpClip` |
| 축소 연산 | 4 | `OpSum`, `OpMean`, `OpMax`, `OpArgmax` |
| 형상 및 텐서 생성 | 13 | `OpConcat`, `OpStack`, `OpReshape`, `OpTranspose`, `OpPermute`, `OpSqueeze`, `OpUnsqueeze`, `OpZeros`, `OpOnes`, `OpFull`, `OpArange`, `OpZerosLike`, `OpOnesLike` |
| 어텐션 / 축약 | 2 | `OpSdpa`, `OpEinsum` |
| 상태형 RNG (리프팅) | 3 | `OpRandn`, `OpRandnLike`, `OpRand` |
| 인플레이스 변이 (정화) | 8 | `InPlaceAdd`, `InPlaceSub`, `InPlaceMul`, `InPlaceRelu`, `InPlaceSilu`, `InPlaceGelu`, `InPlaceTanh`, `InPlaceSigmoid` |
| **합계** | **58** | `ALL_CANONICAL_REWRITE_OPS` (`synop::<category>::<name>`) |
:::

:::details `synop-translate` 핵심 심볼 매트릭스
| 심볼 | 모듈 | 역할 / 보장 |
| :--- | :--- | :--- |
| `FrameworkDialect` | `crates/synop-translate/src/ir.rs` | 허브를 도는 7개 입출력 방언 열거형. |
| `DialectVerifier` | `crates/synop-translate/src/verifier.rs` | 인플레이스 연산 SSA 자동 정화, RNG 키 리프팅, IR 불변식 검증. |
| `WeightTranslator` | `crates/synop-translate/src/weights.rs` | 오버플로 검사와 유한값 검증을 적용한 `WeightRemapPlan` 생성 및 실행. |
| `HubOracle` | `crates/synop-translate/src/oracle.rs` | 순수 Rust `f64` 누적 골든 순전파 오라클 및 `NormChecker`/`GradientChecker` 인증기. |
| `EquivalenceVerifier` | `crates/synop-translate/src/oracle.rs` | 원소별 `(rtol, atol)` 및 코사인 유사도 프레임워크 간 검증. |
| `RewriteRegistry` | `crates/synop-translate/src/rewriter.rs` | 58개 `CanonicalOpKey`를 7개 타깃 방언으로 매핑하는 Rust SSOT. |
| `has_dynamic_control_flow` | `python/synop/translate/source_rewriter.py` | `mode="auto"`에서 정식 IR과 재작성 경로를 가르는 AST 분류기. |
| `transpile_code` | `python/synop/translate/transpiler.py` | 두 모드 모두 `MigrationReceipt`를 반환하는 공개 파사드. |
:::
