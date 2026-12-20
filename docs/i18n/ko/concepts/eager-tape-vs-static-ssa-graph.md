# 즉시 실행 `Tape` vs 정적 SSA `IrGraph`

:::tldr
- **목표** | `synop-autograd`의 동적 역모드 `Tape`/VJP 실행과 `synop-graph`의 컴파일형 정적 SSA `IrGraph` 실행을 비교합니다.
- **파이프라인** | `GraphTracer` -> `IrGraph` -> `dce_pass` -> `cse_pass` -> `fusion_pass` -> `MemoryPlanner` -> `GraphExecutor` (`capture_cuda_graph` / `replay_cuda_graph`)
- **보장** | `synop-graph` 전역 `#![forbid(unsafe_code)]`, 스텝별 동적 할당 0회의 탐욕적 최선 적합 정적 슬롯 재사용, 단일 실행 `CUgraphExec` 재생.
:::

---

## 1. SynOP의 두 가지 실행 모델

동적 역모드 자동미분은 연산을 실행하면서 기록하므로 파이썬 방식 디버깅과 자유로운 제어 흐름에 유리합니다. 반면 컴파일형 정적 그래프는 연산을 아레나 기반 SSA DAG로 고정한 뒤 최적화 패스, 메모리 계획, 커널 퓨전을 수행합니다.

SynOP은 두 엔진을 모두 일급 계층으로 유지합니다. 불규칙한 제어 흐름을 실험할 때는 `Tape`를 사용하고, 반복적인 학습·추론 루프는 `IrGraph`와 `GraphExecutor`로 컴파일합니다.

:::cards
@card [즉시 실행] `Tape` 및 `TrackedTensor` (`synop-autograd`)
순전파 실행 중 `TapeNode`를 동적으로 기록하고 `backward_from_loss()` 또는 `backward()`로 역순 순회해 `GradStore`를 채웁니다. 컴파일 단계 없이 동적 분기와 암묵적 VJP(`implicit_vjp`)를 지원합니다.

@card [정적 IR] `IrGraph` (`synop-graph/src/ir.rs`)
체크포인트 그룹과 재계산 에포크를 포함한 `ValueId`, `NodeId`, `ValueMeta`, `IrOp`를 조밀한 아레나에 저장합니다. `GraphBuilder`로 직접 구성하거나 `GraphTracer`와 `TracedTensor`로 추적 캡처합니다.

@card [패스] 컴파일러 파이프라인 (`passes.rs`)
`optimize_graph`는 `DCE -> CSE -> Fusion -> DCE`(`dce_pass`, `cse_pass`, `fusion_pass`)를 실행합니다. `optimize_graph_general`은 `FusionPolicy` 기반 `general_fusion_pass`로 `FusedRegionIr` 서브그래프를 생성합니다.

@card [런타임] `GraphExecutor` (`executor.rs`)
`compile()` 또는 `compile_jit()`에서 `MemoryPlanner::plan`을 한 번 실행해 `input_buffers`, `slot_buffers`, `output_buffers`를 사전 할당합니다. 선택적으로 `InGraphAdamWState`를 내장하고 `capture_cuda_graph()`와 `replay_cuda_graph()`로 전체 스텝을 재생합니다.
:::

```mermaid
flowchart TD
    subgraph EAGER["동적 역모드 (synop-autograd)"]
        FWD["순전파 연산 실행<br/>TrackedTensor"]:::copper
        TAPE["Tape (Vec&lt;TapeNode&gt;)<br/>스텝별 동적 기록"]:::copper
        BWD["backward_from_loss() / backward()<br/>GradStore VJP 순회"]:::copper
    end

    subgraph STATIC["컴파일형 정적 SSA 그래프 (synop-graph)"]
        TR["GraphBuilder / GraphTracer<br/>IrGraph (ValueId + NodeId + IrOp)"]:::teal
        AD["정적 그래프 자동미분<br/>build_ce_backward_graph() / build_mse_backward_graph()"]:::teal
        OPT["optimize_graph()<br/>DCE -&gt; CSE -&gt; Fusion -&gt; DCE"]:::teal
        MEM["MemoryPlanner::plan()<br/>최선 적합 선형 스캔 슬롯"]:::teal
        EXEC["GraphExecutor<br/>사전 할당 버퍼 + CudaGraphExec"]:::teal
    end

    FWD --> TAPE --> BWD
    TR --> AD --> OPT --> MEM --> EXEC
    EXEC -->|"replay_cuda_graph()"| EXEC
```

---

## 2. 동적 `Tape` vs 컴파일형 `IrGraph`

즉시 실행 `Tape`는 매 스텝의 모든 연산마다 디스패치, 할당, 커널 실행 오버헤드를 치릅니다. 현재 연산을 실행하기 전에 후속 노드를 알 수 없어 `Add + RmsNorm` 퓨전이나 정적 버퍼 재활용이 불가능합니다.

정적 `IrGraph`는 전체 DAG를 실행 전에 확인합니다. 불필요한 노드를 제거하고 순수 표현식을 중복 제거하며, 메모리 대역폭 병목 구간을 단일 퓨전 커널로 묶고 중간 텐서를 재사용 슬롯에 배치합니다.

:::compare
@col bad 동적 역모드 `Tape` (즉시 실행)
- 매 순전파 스텝마다 `TapeNode` 레코드와 중간 버퍼를 새로 할당합니다.
- 호스트가 커널을 개별 디스패치해 작은 텐서에서 런치 지연이 그대로 노출됩니다.
- 연산 간 전역 생존 구간을 증명할 수 없어 최대 활성화 메모리가 저장 텐서 합에 가깝게 유지됩니다.
- 퓨전이나 그래프 재생 없이 매 반복마다 동일한 연산 시퀀스를 다시 해석합니다.

@col good 정적 SSA `IrGraph` + `GraphExecutor`
- `dce_pass`(`graph.outputs` 역방향 DFS), 에포크 범위 `cse_pass`, `fusion_pass`(`FusedAddRmsNorm`, `FusedBiasAct`)를 실행합니다.
- `MemoryPlanner`가 `[def_step, last_use_step]` 구간을 계산해 스텝별 할당 0회로 `SlotSpec` 버퍼를 재사용합니다.
- 최적화 전에 체크포인트 재계산을 포함한 정적 역전파 그래프(`build_ce_backward_graph`, `build_mse_backward_graph`)를 생성합니다.
- 순전파·역전파·선택적 인그래프 `AdamW`를 하나의 `CudaGraphExec`으로 캡처해 `cuGraphLaunch`로 실행합니다.
:::

---

## 3. 트레이싱에서 단일 실행 CUDA Graph 재생까지

`GraphExecutor::compile()`은 `optimize` 활성화 시 `optimize_graph`를 실행하고 그래프 구조를 고정합니다. CPU 워크로드에서는 `compile_jit()`이 `optimize_graph_general`을 실행하고 `FusedRegionIr` 노드에 `PointsToAliasDb` 검증과 네이티브 `x86_64` AVX2+FMA JIT 코드를 결합합니다.

:::steps
#### 1. SSA 그래프 캡처 또는 직접 구성
`GraphTracer`와 `TracedTensor`로 연산을 기록하거나 `GraphBuilder`로 `IrOp` 노드를 직접 추가합니다. 입력은 `StorageLoc::Input(slot)`에, 학습 가중치는 `StorageLoc::Param(param_idx)`에 매핑됩니다.

#### 2. 정적 역전파 및 체크포인트 에포크 추가
`build_ce_backward_graph` 또는 `build_mse_backward_graph`를 호출해 같은 `IrGraph` 안에 정적 VJP 노드를 생성합니다. 활성화 재계산 에포크는 패스 실행 전에 추가 연산량으로 메모리 상한을 조절합니다.

#### 3. DCE, CSE, 퓨전 패스 실행
`optimize_graph`가 `dce_pass`, `cse_pass`, `fusion_pass`, 후행 `dce_pass` 순서로 실행합니다. `Add + RmsNorm` 쌍은 `FusedAddRmsNorm`으로, `AddBias + Activation` 쌍은 `FusedBiasAct`으로 통합됩니다.

#### 4. 선형 스캔 컬러링으로 정적 버퍼 슬롯 계획
`MemoryPlanner::plan`은 입력·파라미터·출력을 고정한 뒤 위상 정렬 순서로 활성 연산 노드의 `[def_step, last_use_step]`을 계산합니다. 각 중간 값은 `ScalarDType`이 같고 `slot_free_after < my_def`인 가장 작은 유휴 `SlotSpec`을 배정받습니다.

#### 5. 사전 할당 및 선택적 CUDA Graph 캡처
`GraphExecutor`는 컴파일 시 `input_buffers`, `slot_buffers`, `output_buffers`를 한 번만 할당합니다. `enable_in_graph_adamw()`로 옵티마이저 갱신을 그래프에 포함하고 `capture_cuda_graph()`로 `CudaGraphExec`을 기록해 `replay_cuda_graph()`를 반복 호출합니다.
:::

---

## 4. 컴파일러 패스 및 타입 레퍼런스

:::details `synop-autograd` 및 `synop-graph` 핵심 심볼 매트릭스
| 심볼 | 크레이트 / 모듈 | 역할 / 핵심 불변식 |
| :--- | :--- | :--- |
| `Tape` / `TrackedTensor` | `synop-autograd/src/tape.rs` | `TapeNode` 레코드를 저장하는 동적 역모드 테이프; `GradStore`를 생성합니다. |
| `IrGraph` / `GraphBuilder` | `synop-graph/src/ir.rs` | `ValueId(u32)` 및 `NodeId(u32)`로 인덱싱하는 조밀한 아레나 SSA IR. |
| `dce_pass` | `synop-graph/src/passes.rs` | `graph.outputs` 역방향 DFS로 도달 불가능한 비소스 노드를 제거합니다. |
| `cse_pass` | `synop-graph/src/passes.rs` | `CseKey`를 키로 사용하는 교환법칙 기반·에포크 범위 중복 제거. |
| `fusion_pass` | `synop-graph/src/passes.rs` | `Add + RmsNorm -> FusedAddRmsNorm`, `AddBias + Act -> FusedBiasAct` 재작성. |
| `general_fusion_pass` | `synop-graph/src/fusion.rs` | `FusedRegionIr`를 방출하는 정책 기반 DAG 서브그래프 퓨전. |
| `MemoryPlanner::plan` | `synop-graph/src/passes.rs` | 탐욕적 최선 적합 선형 스캔 컬러링; `naive_intermediate_bytes`와 `planned_intermediate_bytes`를 보고합니다. |
| `GraphExecutor::compile` | `synop-graph/src/executor.rs` | `optimize_graph`와 `MemoryPlan`을 실행하고 정적 버퍼를 한 번만 사전 할당합니다. |
| `GraphExecutor::compile_jit` | `synop-graph/src/executor.rs` | `optimize_graph_general`, `PointsToAliasDb` 검사, `x86_64` AVX2+FMA W^X JIT 준비. |
| `capture_cuda_graph` | `synop-graph/src/executor.rs` | 스트림 실행을 `CudaGraphExec`으로 캡처해 `cuGraphLaunch` 재생을 수행합니다. |
| `InGraphAdamWState` | `synop-graph/src/executor.rs` | 퓨전 학습 스텝용 `m_bufs`, `v_bufs`, `step_counter`를 `GraphExecutor` 내부에 보관합니다. |
:::
