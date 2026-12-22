# 즉시 실행 `Tape` vs 정적 SSA `IrGraph`

:::tldr
- **해결하는 문제** | PyTorch 스타일의 즉시 실행(Eager) 자동미분은 동적 분기와 디버깅에 강하지만, 매 스텝 커널 런치 지연·임시 버퍼 재할당·커널 간 메모리 왕복(HBM 병목)이 반복됩니다. 반대로 순수 정적 그래프는 동적 형상(가변 시퀀스 길이·분기)에 취약합니다.
- **통합 설계** | SynOP은 `synop-autograd`의 즉시 실행 엔진(역모드 `Tape` · 순모드 `DualTensor` · 암묵적 미분 `ImplicitIftSolver` · `NeuralOdeAdjoint`)과 `synop-graph`의 정적 SSA 컴파일러(`IrGraph` → `DCE`/`CSE`/`Fusion` → `MemoryPlanner` → `SymbolicJitExecutor` · `TieredJitEngine` · `CudaGraphExec`)를 단일 `DenseTensor` 위에 공존시킵니다.
- **런타임·언어 지원** | `synop-graph` IR·패스·메모리 플래너 전역 `#![forbid(unsafe_code)]`, 스텝별 동적 할당 0회의 정적 슬롯 재사용, `GuardKey7Layer` 기반 가변 형상 캐시, **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6개 개발용 언어 동등 지원.
:::

---

## 1. 기존 프레임워크들은 미분을 어떻게 처리하는가

딥러닝 프레임워크의 자동미분 설계는 **"실행 시점에 그래프를 그릴 것인가, 실행 전에 그래프를 고정할 것인가"**라는 축을 중심으로 발전해 왔습니다.

- **PyTorch (동적 Autograd → 선택적 그래프 컴파일)**:
  - 기본 실행에서는 텐서 연산이 실행될 때마다 C++ `Autograd` 엔진이 `grad_fn` 노드와 간선으로 이루어진 동적 역전파 DAG를 즉석에서 구성합니다(Define-by-Run). 파이썬의 `if`/`for` 분기와 디버거를 그대로 쓸 수 있지만, `loss.backward()`가 끝나면 그래프가 버려지고 매 스텝 커널 런치 지연과 임시 버퍼 할당이 반복됩니다.
  - 이를 보완하기 위해 `torch.compile`(TorchDynamo + AOTAutograd + Inductor)이 순전파·역전파를 한꺼번에 추출해 커널 퓨전과 정적 버퍼 재사용을 수행합니다. 다만 동적 형상이나 파이썬 부수 효과가 섞이면 그래프 단절(graph break)과 재컴파일 오버헤드가 발생합니다.

```mermaid
flowchart LR
    PT1["순전파 연산 호출"]:::copper
    PT2["커널 즉시 실행"]:::copper
    PT3["grad_fn 동적 DAG 기록"]:::copper
    PT4["loss.backward() 역순 실행"]:::teal
    PT5["DAG 폐기 및 파라미터 갱신"]:::slate
    PT6["torch.compile: Dynamo/AOTAutograd 퓨전"]:::teal
    PT1 --> PT2 --> PT3 --> PT4 --> PT5
    PT1 --> PT6 --> PT5
```

- **TensorFlow (정적 그래프 → 즉시 실행 테이프 + AutoGraph)**:
  - TensorFlow 1.x는 계산 그래프(`tf.Graph`)를 먼저 선언하고 역전파 연산을 같은 그래프 안에 정적으로 삽입하는 방식(Define-and-Run)이었습니다. 배포와 최적화에 강했지만, 동적 제어 흐름과 디버깅이 불편했습니다.
  - TensorFlow 2.x는 즉시 실행과 `tf.GradientTape`로 전환해 연산을 테이프에 기록하는 방식을 기본으로 삼았고, 성능이 필요한 구간에는 `@tf.function` + AutoGraph로 파이썬 함수를 정적 그래프 및 XLA 컴파일 대상으로 변환합니다.

```mermaid
flowchart LR
    TF1["v2: GradientTape 진입"]:::copper --> TF2["즉시 실행 및 테이프 기록"]:::copper
    TF2 --> TF3["tape.gradient() 역추적"]:::teal
    TF3 --> TF4["apply_gradients() 갱신"]:::slate
    TF0["v1 / @tf.function"]:::slate --> TF5["정적 tf.Graph 추적"]:::teal
    TF5 --> TF6["XLA 컴파일 및 일괄 실행"]:::teal
    TF6 --> TF4
```

- **JAX (함수형 트레이싱 + `jvp`/`vjp`/`transpose` 변환)**:
  - 상태를 갖지 않는 순수 함수에 추상 값(tracer)을 흘려 보내 SSA 형태의 중간 표현(`Jaxpr`)을 추출한 뒤, 순모드(`jvp`)·역모드(`vjp`)·전치(`transpose`) 같은 프로그램 변환을 조합해 고차 미분과 XLA 컴파일을 통합합니다.
  - 일관된 수학적 합성과 강력한 XLA 퓨전을 얻는 대신, 부수 효과나 가변 상태, 데이터 의존적 동적 제어 흐름은 `lax.cond`/`lax.scan` 같은 전용 프리미티브로 우회해야 합니다.

```mermaid
flowchart LR
    JX1["순수 함수 + Tracer 입력"]:::copper --> JX2["Jaxpr SSA IR 추출"]:::copper
    JX2 --> JX3["jvp / vjp / transpose 변환"]:::teal
    JX3 --> JX4["XLA HLO 최적화 및 퓨전"]:::teal
    JX4 --> JX5["컴파일된 실행 파일 호출"]:::slate
    JX5 --> JX6["새 파라미터 트리 반환"]:::slate
```

| 프레임워크 | 기본 미분 모델 | 그래프 생성·미분 시점 | 강점 | 대표 트레이드오프 |
| :--- | :--- | :--- | :--- | :--- |
| **PyTorch** | 동적 `grad_fn` DAG (+ `AOTAutograd`) | 런타임 기록 (`torch.compile` 시 사전 추출) | 자연스러운 분기·디버깅, 생태계 | 매 스텝 런치/할당 비용, 동적 분기 시 graph break |
| **TensorFlow** | `tf.GradientTape` (+ `@tf.function`) | v1 정적 / v2 런타임 테이프·XLA | 프로덕션 정적 최적화, 배포 도구 | 테이프 경로와 `@tf.function` 경로 간 동작 차이 |
| **JAX** | `Jaxpr` 함수 변환 (`jvp`·`vjp`·`grad`) | 트레이싱 후 컴파일 (XLA) | 고차·순모드 미분 합성, 강한 퓨전 | 순수 함수 제약, 형상 변경 시 재컴파일 |
| **SynOP** | `Tape`·`DualTensor`·`IFT/ODE` + 정적 `IrGraph` | 목적별 선택 (단일 `DenseTensor` 공유) | 즉시 실행·정적 컴파일·순모드/암묵적 미분 공존 | 정적 `IrGraph` 역전파 빌더는 CE/MSE 중심 |

SynOP은 이 계보의 장단점을 분리해, 파이썬 호환 동적 연구·특수 미분(`Tape`, `DualTensor`, `IFT/ODE`)과 할당 0회 정적 SSA 컴파일(`IrGraph` + `MemoryPlanner` + `CudaGraphExec`)을 같은 텐서 표현 위에서 필요에 따라 오가도록 설계했습니다.

```mermaid
flowchart LR
    SY1["단일 DenseTensor"]:::copper --> SY2["즉시 실행: Tape / Dual / IFT"]:::copper
    SY2 --> SY3["VerifiedGrads 검증 후 갱신"]:::slate
    SY1 --> SY4["정적 경로: IrGraph + Bwd 생성"]:::teal
    SY4 --> SY5["DCE/CSE/Fusion + Slot 계획"]:::teal
    SY5 --> SY6["CUDA Graph / JIT 일괄 재생"]:::slate
```

---

## 2. 먼저 알아둘 핵심 용어

- **즉시 실행 자동미분 (Eager / Define-by-Run Autograd)**: 연산을 호출하는 즉시 커널을 실행하면서 동시에 역전파에 필요한 기록(`TapeNode`)을 테이프에 쌓는 방식입니다. 파이썬 `if`/`for` 분기나 입력 데이터에 따라 구조가 바뀌는 모델을 그대로 미분할 수 있습니다.
- **역모드 VJP (`Tape`) vs 순모드 JVP (`DualTensor`)**:
  - **역모드 (Reverse-Mode, VJP)**: 스칼라 손실 $L$에서 모든 파라미터로 거꾸로 미분합니다($\mathbb{R}^N \to \mathbb{R}^1$에 최적, 일반 딥러닝 학습의 기본).
  - **순모드 (Forward-Mode, JVP)**: 값과 접선 벡터 $(x, \dot{x})$를 쌍(`DualTensor`)으로 함께 전파합니다($\mathbb{R}^1 \to \mathbb{R}^M$, 야코비안-벡터 곱, 고차 미분, PINN 물리 편미분에 필수).
- **SSA (Static Single Assignment, 정적 단일 대입) IR**: 그래프 안의 모든 값(`ValueId`)이 정확히 한 번만 정의되고 이후 불변인 중간 표현입니다. 값이 덮어쓰이지 않으므로 죽은 코드 제거(`DCE`), 공통 부분식 제거(`CSE`), 생존 구간(`[def_step, last_use_step]`) 기반 버퍼 재활용을 수학적으로 안전하게 증명할 수 있습니다.
- **커널 퓨전 (Kernel Fusion)**: `Add` 후 `RmsNorm`처럼 연속된 메모리 바운드 연산을 하나의 커널(`FusedAddRmsNorm`, `FusedRegionIr`)로 합쳐 중간 텐서를 HBM(VRAM)에 쓰고 다시 읽는 왕복 대역폭을 없애는 최적화입니다.
- **활성화 체크포인팅 (Activation Checkpointing / Recomputation)**: 순전파의 모든 중간 활성화를 메모리에 보관하지 않고 구간 경계만 저장한 뒤, 역전파 시 해당 구간을 재계산(`begin_checkpoint`/`end_checkpoint`)해 VRAM 상한을 낮추는 기법입니다.
- **CUDA Graph (`CUgraphExec`)**: 수백 개의 개별 GPU 커널 런치를 한 번 스트림에 녹화(`capture_cuda_graph`)한 뒤 이후 스텝에서는 단 한 번의 `cuGraphLaunch`(`replay_cuda_graph`)로 전체 스텝을 재생해 호스트 CPU 디스패치 지연을 제거하는 기능입니다.

---

## 3. 발생하는 문제와 SynOP의 해결 방향

딥러닝 프레임워크는 늘 두 상반된 요구 사이에서 충돌합니다.

1. **즉시 실행(`Tape`)만 쓰면 생기는 병목**:
   - 작은 배치나 디코딩 스텝에서 GPU 연산 시간보다 CPU의 커널 런치 지연이 더 커집니다.
   - `Add → RmsNorm`, `Bias → GELU` 같은 원소별 연산마다 HBM 읽기·쓰기가 반복됩니다.
   - 연산이 끝날 때까지 후속 그래프를 알 수 없어 중간 활성화 버퍼를 전역적으로 재활용할 수 없습니다.
2. **순수 정적 그래프만 쓰면 생기는 한계**:
   - 조건부 분기, 가변 시퀀스 길이, 고정점 반복(DEQ/Neural ODE) 모델에서 형상이 바뀔 때마다 그래프를 매번 재컴파일하는 컴파일 폭풍(recompilation storm)이 발생합니다.

SynOP은 이를 **이원 실행 + 심볼릭 가드 계층**으로 해결합니다.
- **탐색·동적 제어 흐름·과학 ML 미분**에는 `synop-autograd`의 `Tape`(역모드), `DualTensor`(순모드·고차 미분), `ImplicitIftSolver`(고정점 암묵적 미분), `NeuralOdeAdjoint`(연속시간 역전파)를 바로 씁니다.
- **반복 학습·고처리량 추론 루프**는 `GraphTracer` 또는 `GraphBuilder`로 SSA `IrGraph`를 고정한 뒤, `optimize_graph` → `MemoryPlanner` → `GraphExecutor`로 컴파일해 **스텝당 할당 0회 + 퓨전 커널 + 인그래프 `AdamW` + 단일 `CUgraphExec` 재생**으로 실행합니다.
- **가변 시퀀스 길이·정밀도 전환·LoRA 어댑터 교체**가 필요한 구간은 `SymEngine` + `GuardKey7Layer`(`SymbolicGuardCache`) + `SymbolicJitExecutor`가 심볼릭 차원과 정밀도 에포크·어댑터 태그를 키로 캐시해 불필요한 재컴파일을 차단합니다.

---

## 4. 프레임워크 내부에서 역전파가 실제로 처리되는 방식

두 엔진은 같은 연쇄 법칙(Chain Rule)을 구현하지만, **그레디언트를 계산·누적·보관하는 시점과 자료구조**가 근본적으로 다릅니다.

### 4-1. 동적 `Tape`의 런타임 역전파 (`synop-autograd/src/tape.rs`)
1. **순전파 기록 (`OpRecord`)**: `tape.matmul(&a, &b)`나 `tape.sdpa(...)`를 호출하면 커널을 즉시 실행한 뒤, `Tape.nodes: Vec<TapeNode>` 뒤에 `(requires_grad, OpRecord)`를 추가합니다. 이때 `OpRecord`는 전체 그래프가 아니라 역전파 공식에 꼭 필요한 최소 입력(`NodeId`)과 보조 통계(`RmsNorm`의 `rstd`, `SDPA`의 `lse`와 `o`)만 보관합니다.
2. **역순 1-패스 VJP 순회**: `backward_from_loss(loss_id)`가 호출되면 노드 수와 같은 길이의 `GradStore { grads: Vec<Option<DenseTensor>> }`를 만들고, 손실 노드 자리에 상류 그레디언트 `1.0`을 넣은 뒤 `nodes`를 뒤에서 앞으로(`(0..len).rev()`) 단 한 번 훑습니다.
3. **국소 VJP 실행 & 다중 소비자 합산 (Fan-out Accumulation)**:
   - 현재 노드에 상류 그레디언트 $dY$가 도착해 있으면 해당 `OpRecord`의 국소 VJP 커널을 즉시 실행합니다. 예를 들어 $Y = A B^T$라면 $dA = dY \cdot B$, $dB = dY^T \cdot A$를 계산합니다.
   - 잔차 연결(`x + f(x)`)이나 공유 가중치처럼 하나의 텐서가 여러 연산의 입력으로 쓰였을 때는 `GradStore::accumulate()`가 `grads[target]`에 기존 값이 있으면 `add(ctx, &existing, &grad)`로 합산하고, 없으면 그대로 기록합니다.
4. **수치 안전 게이트**: 역전파가 끝나면 `VerifiedGrads::verify()`가 4바이트 디바이스 래치로 `NaN`/`Inf` 여부를 확인한 뒤 `AdamW::step`으로 넘겨 오염된 그레디언트가 가중치를 망가뜨리지 못하게 막습니다.

### 4-2. 정적 SSA `IrGraph`의 컴파일 타임 역전파 (`synop-graph/src/autodiff.rs`)
1. **역전파 자체를 SSA 노드로 생성**: `build_ce_backward_graph` / `build_mse_backward_graph`는 런타임에 미분을 실행하지 않고, **컴파일 시점에 순전파 `IrGraph` 뒤에 역전파 `IrOp` 노드들(`RmsNormBwd`, `SwiGluBwd`, `CausalSdpaBwd`, `EmbeddingBwd` 등)을 이어 붙여 하나의 결합 그래프(`joint: IrGraph`)**를 만듭니다.
2. **정적 `grad_map`과 명시적 `Add` 노드**: 순전파 노드를 역위상 순서(`(0..fwd_node_count).rev()`)로 순회하면서 `grad_map: HashMap<ValueId, ValueId>`에 각 값의 그레디언트 `ValueId`를 매핑합니다. 다중 소비자(fan-out)가 발생하면 그래프 안에 명시적인 `IrOp::Add` 노드를 추가해 합산을 표현합니다.
3. **체크포인팅의 재계산 에포크(`epoch = g + 1`) 원리**:
   - `enable_checkpointing == true`일 때 역전파가 체크포인트 구간 `g`에 처음 진입하면, 경계 입력(`ValueId`)으로부터 구간 `g`의 순전파 노드들을 새 에포크 번호(`epoch = g + 1`)로 복제(`val_remat_map`)해 역전파 노드 직전에 삽입합니다.
   - **에포크를 분리하는 핵심 이유**: 만약 후속 `cse_pass`가 순전파(`epoch = 0`)와 재계산(`epoch = g + 1`)을 같은 표현식으로 합쳐 버리면, 순전파 활성화가 역전파 끝까지 살아남아 메모리 절감 효과가 완전히 사라집니다. SynOP의 `cse_pass`는 **동일 에포크 내부에서만** 중복을 제거하므로, 순전파 중간 텐서는 일찍 수명이 끝나고 `MemoryPlanner`가 그 버퍼 슬롯을 즉시 다른 연산에 재할당합니다.
4. **순전파 + 역전파 + 옵티마이저의 단일 DAG 최적화**: 순전파와 역전파가 하나의 `IrGraph` 안에 들어 있으므로, `dce_pass`는 미분이 필요 없는 가지를 통째로 지우고, `fusion_pass`·`MemoryPlanner`는 순전파에서 수명이 끝난 버퍼 슬롯을 역전파 그레디언트 버퍼로 그대로 재활용합니다.

### 4-3. 테이프를 쌓지 않는 특수 미분 경로 (`DualTensor` · `IFT` · `Neural ODE`)
- **순모드 `DualTensor`**: 역전파 테이프를 만들지 않고 순전파 한 번으로 값 $y$와 접선 벡터 $\dot{y} = J_f(x)\dot{x}$를 동시에 계산합니다(`DiffLevelId` 중첩으로 2차 이상 고차 미분 가능).
- **암묵적 미분 (`ImplicitIftSolver` · `NeuralOdeAdjoint`)**: 고정점 반복 $z^* = f_\theta(z^*, x)$이나 연속시간 ODE 적분 궤적 전체를 테이프에 저장하면 메모리가 반복 횟수에 비례해 폭발합니다. SynOP은 수렴점 $z^*$에서 음함수 정리(IFT) 선형 방정식을 풀거나 연속 Adjoint 방정식을 역적분해 $O(1)$ 메모리로 정확한 그레디언트를 구합니다.

---

## 5. 핵심 구조

:::cards
- **즉시 실행 자동미분 (`synop-autograd`)** | 역모드 `Tape`·`TrackedTensor`·`GradStore`·`VerifiedGrads`, 순모드 `DualTensor`(`DiffLevelId` 중첩), 암묵적 미분 `ImplicitIftSolver`·`NeuralOdeAdjoint`·`pinn_pde_derivatives` 제공
- **정적 SSA IR & 패스 (`synop-graph`)** | 조밀 아레나 `IrGraph`(`ValueId`·`NodeId`·`IrOp`), 정적 역전파(`build_ce_backward_graph`·`build_mse_backward_graph`), `DCE → CSE(에포크 범위) → Fusion → DCE`, 정책 기반 `general_fusion_pass`(`FusedRegionIr`)
- **메모리 플래너 & 에일리어싱 검증** | `MemoryPlanner::plan`이 `[def_step, last_use_step]` 선형 스캔 최선 적합 컬러링으로 스텝당 동적 할당 0회 달성; `PointsToAliasDb::verify_hazard_free`로 버퍼 덮어쓰기 위험 사전 차단
- **티어드 JIT · AOT · CUDA Graph** | `SymbolicJitExecutor` + `GuardKey7Layer`(심볼릭 형상·정밀도 에포크·LoRA 태그), `TieredJitEngine`(`x86_64` AVX2+FMA JIT / PTX·SPIR-V 코드생성 / `SynopModelContainer` AOT v3), `GraphExecutor::capture_cuda_graph` + `InGraphAdamWState`
:::

```mermaid
flowchart TD
    subgraph EAGER["즉시 실행 엔진 (synop-autograd)"]
        FWD["순전파 실행<br/>TrackedTensor / DualTensor"]:::copper
        TAPE["동적 기록<br/>Tape(VJP) · ForwardDual(JVP) · IFT/ODE"]:::copper
        BWD["역전파 & 검증<br/>GradStore -> VerifiedGrads"]:::copper
    end

    subgraph STATIC["정적 SSA 컴파일러 (synop-graph)"]
        TR["그래프 생성<br/>GraphTracer / GraphBuilder -> IrGraph"]:::teal
        AD["정적 자동미분 & 체크포인팅<br/>build_ce/mse_backward_graph + 재계산 에포크"]:::teal
        OPT["최적화 패스<br/>DCE -> CSE -> Fusion(FusedRegionIr) -> DCE"]:::teal
        MEM["메모리 & 안전 검증<br/>MemoryPlanner(선형 스캔) + PointsToAliasDb"]:::teal
        EXEC["실행 백엔드<br/>GraphExecutor · SymbolicJitExecutor · CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph() / GuardKey7Layer 캐시 적중"| EXEC
```

---

## 6. 기존 방식과 차이

:::compare
- **즉시 실행 `Tape` 단독 사용** | 매 스텝 `TapeNode`와 중간 버퍼를 새로 할당합니다. 연산 간 전역 생존 구간을 알 수 없어 피크 활성화 메모리가 크고, `Add + RmsNorm` 같은 커널 퓨전과 단일 `cuGraphLaunch` 재생이 불가능합니다.
- **정적 SSA `IrGraph` + `SymbolicJitExecutor`** | 컴파일 시 1회 `optimize_graph`·`MemoryPlanner::plan`으로 `SlotSpec` 버퍼를 사전 할당해 스텝당 동적 할당 0회를 달성합니다. 순전파·역전파·`InGraphAdamWState`를 하나의 `CudaGraphExec`으로 묶어 재생하며, 가변 형상은 `GuardKey7Layer` 심볼릭 캐시로 재컴파일을 최소화합니다.
:::

---

## 7. 실행 흐름과 6개 개발용 언어 매핑

:::steps
1. **실행 모드 선택**: 데이터 의존적 제어 흐름·고차 미분·PINN/ODE 연구 단계는 `synop-autograd`의 `Tape`/`DualTensor`/`ImplicitIftSolver`로 즉시 실행합니다.
2. **SSA 그래프 캡처 및 정적 역전파 생성**: 고정 패턴의 학습·추론 블록은 `GraphTracer`(또는 `GraphBuilder`)로 `IrGraph`를 만들고, 필요 시 `checkpoint` 경계와 `build_ce_backward_graph`/`build_mse_backward_graph`를 붙입니다.
3. **패스 최적화 및 정적 슬롯 계획**: `GraphExecutor::compile()`(또는 CPU 퓨전용 `compile_jit()`)이 `DCE → CSE → Fusion → DCE`와 `MemoryPlanner::plan`을 실행해 `input_buffers`·`slot_buffers`·`output_buffers`를 1회 사전 할당하고 `PointsToAliasDb`로 메모리 해저드를 검증합니다.
4. **인그래프 옵티마이저 & CUDA Graph 재생**: 학습 루프에서는 `enable_in_graph_adamw()`로 옵티마이저 스텝까지 그래프 안에 넣고, `capture_cuda_graph()` → `replay_cuda_graph()`를 반복합니다. 배포 시에는 `TieredJitEngine::freeze_to_aot_v3_bytes()`로 `SynopModelContainer`에 동결할 수 있습니다.
5. **6개 프로그래밍 언어 동등 호출**: `Tape`·`AdamW`·`GraphBuilder`·`IrGraph`·`GraphExecutor`·`SymbolicJitExecutor`는 C99 ABI(`synop_c_autograd.h`, `synop_c_graph.h`)를 통해 **Rust · Python(`synop.autograd`, `synop.graph`) · TypeScript(`synop-node`) · C99/C++20(`synop/graph.hpp`) · C#/Unity(`SynOP.Graph`) · Java 23(`rs.synop.graph`)** 6개 언어 모두에서 동일한 의미로 호출할 수 있습니다.
:::

---

## 8. 현재 제약과 주의점

- **정적 역전파 빌더 범위**: `IrGraph` 내부 정적 역전파 생성기(`autodiff.rs`)는 현재 `build_ce_backward_graph`와 `build_mse_backward_graph`를 제공합니다. 임의의 사용자 정의 손실 함수나 데이터 의존적 분기(`if loss > threshold`)는 `synop-autograd`의 `Tape` 경로를 사용해야 합니다.
- **네이티브 CPU JIT 아키텍처 조건**: `x86_jit.rs`의 AVX2+FMA W^X 네이티브 JIT 컴파일러는 `x86_64` 호스트에서만 활성화되며, `aarch64` 등 비-x86 CPU에서는 `FusedRegionIr::eval_cpu_tensors` 안전 인터프리터 경로로 자동 폴백합니다.
- **CUDA Graph 캡처 제약**: `capture_cuda_graph()`는 캡처 구간 안에 호스트 동기화(D2H 복사나 동적 메모리 할당)가 없어야 하며, 입력 형상이 변경될 때는 `SymbolicJitExecutor`의 `slot_capacity_rows` 상한 안에서 패딩하거나 `GuardKey7Layer`로 재캡처해야 합니다.

---

:::details 구현 명세 (`synop-autograd` 및 `synop-graph` 핵심 심볼 매트릭스)

| 심볼 | 크레이트 / 모듈 | 역할 및 핵심 불변식 |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` / `GradStore` | `synop-autograd/src/tape.rs` | 동적 역모드 자동미분 테이프; `VerifiedGrads`로 NaN/Inf 전파 차단 |
| `DualTensor` / `ForwardDualGuard` | `synop-autograd/src/forward_dual.rs` | `DiffLevelId` 중첩 지원 순모드 JVP 및 고차 미분 엔진 |
| `ImplicitIftSolver` / `NeuralOdeAdjoint` | `synop-autograd/src/implicit.rs` | 고정점 암묵적 미분(IFT VJP), RK4 연속시간 Adjoint, PINN 편미분 |
| `IrGraph` / `GraphBuilder` / `GraphTracer` | `synop-graph/src/ir.rs`, `tracer.rs` | `ValueId(u32)`·`NodeId(u32)` 조밀 아레나 SSA IR 및 체크포인트 에포크 |
| `dce_pass` / `cse_pass` / `fusion_pass` | `synop-graph/src/passes.rs` | 역방향 DFS 죽은 코드 제거, 에포크 범위 교환법칙 CSE, `FusedAddRmsNorm`/`FusedBiasAct` |
| `general_fusion_pass` / `FusedRegionIr` | `synop-graph/src/fusion.rs` | `FusionPolicy` 기반 일반 DAG 서브그래프 퓨전 및 구조 지문(`structural_fingerprint`) |
| `MemoryPlanner::plan` / `PointsToAliasDb` | `synop-graph/src/passes.rs`, `alias_guard_aot.rs` | `[def_step, last_use_step]` 최선 적합 슬롯 컬러링(할당 0회) + 해저드 무결성 검증 |
| `SymEngine` / `GuardKey7Layer` / `SymbolicJitExecutor` | `synop-graph/src/sym_engine.rs`, `tiered_jit.rs` | 심볼릭 차원 증명, 정밀도 에포크·LoRA 어댑터 무효화 캐시 |
| `GraphExecutor` / `InGraphAdamWState` | `synop-graph/src/executor.rs` | 정적 버퍼 사전 할당, 인그래프 `AdamW`, `capture_cuda_graph` / `replay_cuda_graph` |
| `TieredJitEngine` / `SynopModelContainer` | `synop-graph/src/tiered_jit.rs`, `x86_jit.rs` | `x86_64` AVX2+FMA JIT, PTX/SPIR-V 코드생성, AOT v3 동결/로드 |
:::
