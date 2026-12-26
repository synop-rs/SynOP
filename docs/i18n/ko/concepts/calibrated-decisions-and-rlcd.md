# 보정된 System-1 의사결정과 RLCD (`synop-serve::exec::decision` & `synop-framework::rl::calibrated_decision`)

:::tldr
- **해결하는 문제** | 자유 형식 자기회귀 사고 사슬(CoT)은 분류·라우팅·안전성 게이팅·루브릭 채점 작업에 다중 토큰 언어화 비용(verbalization tax)을 부과하며, 언어적으로 표출된 신뢰도 또한 보정되지 않는 문제가 있습니다.
- **통합 설계** | Layer 5(`synop-serve::exec::decision`)는 접두사 자유 `CandidateSuffixTrie` 경로, 강타입 `DecisionPrimitive`, 정확한 통계적 보정(`ECE`, `MCE`, `Brier`, `NLL`, 감쇠 뉴턴-랩슨 `TemperatureScaler`), 그리고 `EscalationPolicy` 게이팅을 평가합니다. Layer 6(`synop-framework::rl::calibrated_decision`)은 엄밀 적정 점수 규칙(`ProperScoringRule`), 매끄러운 리스트와이즈 마진(`TreeListwiseMarginLoss`), 고정 기준 `KL(p_θ || p_ref)` 앵커링, 그리고 정확한 트라이 간선 역전파(`tree_path_calibrated_step`)로 정책을 직접 학습합니다.
- **적용 범위 및 동등성** | 100% 모델 비종속 아키텍처(`INV-5`: Layer 5 내 학습 크레이트 임포트 0개, 두 계층 모두 모델 패밀리 가정 0개)를 유지하며, C99 FFI(`synop_c_serve.h`, `synop_c_rl.h`)와 7개 언어 바인딩(**Rust · Python · TypeScript · C99/C++20 · C# · Java 23 · Go**)을 동등하게 제공합니다.
:::

---

## 1. System-1 보정 의사결정 vs 자기회귀 언어화 비용(Verbalization Tax)

서빙 런타임이 이진 통과/실패 판정, $K$-지 선다 툴·라우트 선택, 또는 서열형 루브릭 점수 부여처럼 유계된 판정(bounded verdict)을 내려야 할 때, 자유 형식 자연어 설명을 생성하는 방식은 세 가지 비용을 초래합니다.

1. **순차 디코딩 지연**: 자기회귀 생성은 최종 정답 토큰을 출력하기 전까지 메모리 대역폭에 구속된 $O(L_{\text{out}})$회의 직렬 순전파 단계를 실행합니다.
2. **파싱 취약성**: 하위 제어기는 비정형 텍스트 문자열에서 구조화된 판정 결과를 추출해야 합니다.
3. **비보정 신뢰도**: 모델이 텍스트로 자기 보고하는 신뢰도(예: `"90% sure"`)는 실제 시퀀스 우도와 약하게 결합되어 있어 선택적 예측(selective prediction) 오류 한계를 빈번히 위반합니다.

SynOP은 빠른 **System-1 보정 의사결정**과 고비용 **System-2 숙고(deliberation)**를 명확히 분리합니다.

```mermaid
flowchart LR
    CTX["컨텍스트 로짓 / 프리픽스 KV"]:::copper
    TRIE["CandidateSuffixTrie (접두사 자유 트라이)"]:::teal
    PRIM["DecisionPrimitive (이진·선택·서열)"]:::teal
    TEMP["TemperatureScaler (뉴턴-랩슨 T)"]:::copper
    GATE["EscalationPolicy (신뢰도·마진·엔트로피)"]:::slate
    S1["FastAccept (System-1, 0 추가 스텝)"]:::teal
    S2["EscalateSystem2 (전체 숙고 / CoT)"]:::copper

    CTX --> TRIE --> PRIM --> TEMP --> GATE
    GATE -->|"모든 경계 통과"| S1
    GATE -->|"경계 하나 이상 위반"| S2
```

:::compare
@col a 자기회귀 언어화 (항상 System-2)
- 문제 난이도와 무관하게 모든 요청에 대해 $L_{\text{out}}$개 토큰을 순차 디코딩합니다.
- 정규식이나 JSON 후처리 파싱이 필요한 비정규화 자유 텍스트를 생성합니다.
- 외부 보상 모델 없이 후보 확률 보정을 직접 최적화할 수 없습니다.

@col b 비자기회귀 System-1 + 선택적 에스컬레이션
- **단일 토큰 후보**: 컨텍스트 종단 로짓 벡터에서 곧바로 **$O(1)$ 추가 디코딩 0스텝**으로 전체 $K$개 후보를 채점합니다.
- **다중 토큰 후보**: 접두사 자유 아레나 트라이에서 공통 접두사 간선을 정확히 한 번만 공유 평가합니다.
- 확신도가 높은 의사결정은 `FastAccept`로 즉시 처리하고, System-2 연산은 `EscalateSystem2` 사례에만 엄격히 배정합니다.
:::

---

## 2. Layer 5 접두사 자유(Prefix-Free) `CandidateSuffixTrie`

`CandidateSuffixTrie`(`crates/synop-serve/src/exec/decision.rs`)는 $K$개의 후보 토큰 시퀀스 $\{c_1, \dots, c_K\}$를 콤팩트한 아레나 할당 트라이(`Vec<TrieNode>`, 루트 인덱스 `0`)로 컴파일하여 모든 후보가 상호 배타적인 리프 노드에서 종료되도록 보장합니다.

- **엄격 생성 (`from_candidates`)**: 빈 후보 목록, 빈 토큰 시퀀스, 중복 시퀀스, 그리고 엄격 접두사 중첩(strict prefix overlap)을 즉시 거부합니다.
- **EOS 모호성 해소 (`from_candidates_with_eos`)**: 어떤 후보가 다른 후보의 엄격 접두사인지 $O(\sum_k |c_k|)$에 탐지하고 `eos_token_id`를 덧붙여 모든 후보가 서로소 리프를 점유하도록 만듭니다.
- **추가 스텝 없는 단일 토큰 고속 경로 (`is_single_token_all` / `score_single_token_logits`)**: `max_depth() == 1`일 때 전체 어휘에 대한 정확한 로그 우도를 `f64`로 계산합니다.
  $$\ell_k = \log P_{\text{vocab}}(t_k \mid \text{ctx}) = z_{t_k} - \operatorname{logsumexp}_{v \in V}(z_v)$$
  이어서 온도 스케일 후보 정규화 $p_k = \operatorname{softmax}_k(\ell_k / T)$를 적용합니다.
- **공유 접두사 다중 토큰 인수분해 (`score_trie_log_probs`)**: `node_log_probs(parent_idx, token_id)`를 **트라이 간선당 최대 1회만** 조회하며(`unique_prefix_paths` / `internal_prefix_nodes`가 루트가 아닌 최소 내부 접두사를 BFS 순서로 열거), 루트에서 리프까지의 정확한 합을 누적합니다.
  $$\ell_k = \log P(c_k \mid \text{ctx}) = \sum_{d=1}^{|c_k|} \log P\!\left(c_{k,d} \mid \text{ctx},\, c_{k,<d}\right)$$
  모든 출력 `CandidateScoreVector`는 `probabilities`, `log_probabilities`, `raw_log_likelihoods`, `best_index`, `confidence`($\max_k p_k$), `margin`($p_{(1)} - p_{(2)}$), 섀넌 `entropy`($H(p) = -\sum_k p_k \ln p_k$), 그리고 `normalized_entropy`($H(p) / \ln K \in [0, 1]$)를 보고합니다.

---

## 3. 강타입 `DecisionPrimitive`와 `DecisionRuntime`

Layer 5는 후보 트라이를 강타입 의사결정 스키마(`DecisionPrimitive`)에 결합하여 구조화된 `DecisionOutput` 변형을 반환합니다.

| 프리미티브 변형 | 스키마 입력 | 구조화 출력 (`DecisionOutput`) | 핵심 통계량 |
| :--- | :--- | :--- | :--- |
| **`Binary`** | `positive_label`, `negative_label`, `positive_tokens`, `negative_tokens` | `BinaryDecision` | `p_positive`, `p_negative`, `verdict`(`p_positive >= p_negative`), `chosen_label`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`Choice`** | `labels` ($K \ge 2$), `candidate_tokens` | `ChoiceDecision` | `best_index`, `best_label`, `probabilities`, `confidence`, `margin`, `entropy`, `normalized_entropy` |
| **`OrdinalScore`** | `levels: Vec<f64>` ($K \ge 2$, 유한값), `labels`, `candidate_tokens` | `OrdinalScoreDecision` | `level_probabilities`, `best_level`, `expected_score`, `score_variance`, `score_std`, 및 `confidence`, `margin`, `entropy` |

`OrdinalScore`의 경우 기댓값, 분산, 그리고 산포 표준편차는 보정된 레벨 분포에서 직접 산출됩니다.

$$\mathbb{E}[L] = \sum_{k=1}^{K} \ell_k \, p_k, \qquad \operatorname{Var}(L) = \sum_{k=1}^{K} p_k \left(\ell_k - \mathbb{E}[L]\right)^2, \qquad \sigma_L = \sqrt{\operatorname{Var}(L)}$$

`DecisionRuntime`은 `TemperatureScaler`, `EscalationPolicy`, 그리고 락프리 원자적 `DecisionGateTelemetry`(`total_decisions`, `fast_accepted`, `escalated`, `fast_accept_rate`, `escalation_rate`)를 조합하여 `evaluate_single_token`, `evaluate_trie`, `evaluate_log_scores` 세 가지 진입점으로 제공합니다.

---

## 4. 통계적 보정과 감쇠 뉴턴-랩슨 `TemperatureScaler`

### 정확한 다중 클래스 보정 지표 (`compute_calibration_metrics`)

검증 세트 확률 벡터 $\{p_i\}_{i=1}^N$와 정답 레이블 $\{y_i\}_{i=1}^N$가 $M$개의 등폭 신뢰도 구간 $B_b = [b/M, (b+1)/M)$(마지막 구간은 $1.0$ 포함 닫힌 구간)으로 분할되어 있을 때 다음 지표를 정확히 산출합니다.

$$\operatorname{ECE} = \sum_{b=1}^{M} \frac{|B_b|}{N} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|, \qquad \operatorname{MCE} = \max_{b:\, |B_b| > 0} \left|\operatorname{acc}(B_b) - \operatorname{conf}(B_b)\right|$$

$$\operatorname{Brier} = \frac{1}{N} \sum_{i=1}^{N} \sum_{k=1}^{K} \left(p_{i,k} - \mathbf{1}[k = y_i]\right)^2, \qquad \operatorname{NLL} = -\frac{1}{N} \sum_{i=1}^{N} \ln\!\left(\max(p_{i,y_i},\, 10^{-15})\right)$$

### $u = \ln T$에 대한 감쇠 뉴턴-랩슨 온도 스케일링

`TemperatureScaler::fit_from_logits`는 정확한 배치 NLL을 최소화하도록 양의 온도 $T = e^u$(동치로 역온도 $\beta = e^{-u}$, $u \in [-10, 10]$로 클램프)를 최적화합니다.

$$\mathcal{L}(u) = \frac{1}{N} \sum_{i=1}^{N} \left(-\beta z_{i,y_i} + \operatorname{logsumexp}_k(\beta z_{i,k})\right)$$

$u$에 대한 해석적 도함수($p_{i,k} = \operatorname{softmax}_k(\beta z_{i,k})$, 확률변수 $Z_i \sim p_i$)는 다음과 같습니다.

$$g(u) = \frac{d\mathcal{L}}{du} = \frac{1}{N} \sum_{i=1}^{N} \beta \left(z_{i,y_i} - \mathbb{E}_{p_i}[Z_i]\right), \qquad F(u) = \frac{\beta^2}{N} \sum_{i=1}^{N} \operatorname{Var}_{p_i}(Z_i), \qquad H(u) = \frac{d^2\mathcal{L}}{du^2} = F(u) - g(u)$$

매 반복마다 최적화기는 양의 정부호 곡률 보호장치($H(u) > 10^{-8}$이면 $\kappa = H(u)$, 아니면 $\max(F(u), 10^{-6})$)를 적용하고, 뉴턴 스텝을 $\Delta u = \operatorname{clamp}(-g/\kappa, -4, 4)$로 제한한 뒤 $|g(u)| \le 10^{-10}$ 또는 $|\Delta u| < 10^{-13}$에 도달할 때까지 Armijo 역추적 선탐색($c_1 = 10^{-4}$)을 수행합니다.

---

## 5. 신뢰도 경계 기반 `EscalationPolicy`

`EscalationPolicy::evaluate`는 보정된 `DecisionOutput`에 대해 네 가지 직교 불확실성 기준을 점검합니다.

| 임계치 필드 | 기본값 | 위반 변형 (`EscalationReason`) | C99 플래그 비트 (`synop_c_serve.h`) |
| :--- | :---: | :--- | :--- |
| `min_confidence` | `0.70` | `LowConfidence` ($\max_k p_k < \tau_{\text{conf}}$) | `SYNOP_SERVE_ESCALATE_LOW_CONFIDENCE` (`1 << 0`) |
| `min_margin` | `0.15` | `NarrowMargin` ($p_{(1)} - p_{(2)} < \tau_{\text{margin}}$) | `SYNOP_SERVE_ESCALATE_NARROW_MARGIN` (`1 << 1`) |
| `max_normalized_entropy` | `0.65` | `HighEntropy` ($H(p)/\ln K > \tau_{H}$) | `SYNOP_SERVE_ESCALATE_HIGH_ENTROPY` (`1 << 2`) |
| `max_ordinal_std` | `None` | `HighOrdinalDispersion` ($\sigma_L > \tau_{\sigma}$, 서열형 전용) | `SYNOP_SERVE_ESCALATE_HIGH_ORDINAL_DISPERSION` (`1 << 3`) |

위반 기준이 하나도 없으면 게이트는 `EscalationDecision::FastAccept`를 출력합니다. 하나라도 위반하면 하위 라우팅과 텔레메트리를 위해 위반 사유 목록 전체를 담아 `EscalationDecision::EscalateSystem2`를 출력합니다.

---

## 6. Layer 6 RLCD: 적정 점수 규칙, 기준 KL 및 트라이 역전파

Layer 6(`crates/synop-framework/src/rl/calibrated_decision.rs`)은 하드 타깃(`DecisionTarget::Hard(y)`) 또는 단체(simplex) 소프트 타깃(`DecisionTarget::Soft(q)`, $q \in \Delta^{K-1}$)에 대해 온도 스케일된 후보 확률 $p = \operatorname{softmax}(s / \tau)$ 위에서 보정된 의사결정 정책을 직접 학습합니다.

### 엄밀 적정 점수 규칙 (`ProperScoringRule`)

| 변형 | 수식 | 정확한 기울기 성질 |
| :--- | :--- | :--- |
| **`LogScore`** | $\mathcal{L}_{\text{log}} = -\sum_k q_k \ln p_k$ | $\partial \mathcal{L} / \partial u_i = (\sum_k q_k) p_i - q_i$ |
| **`BrierScore`** *(기본값)* | $\mathcal{L}_{\text{brier}} = \sum_k (p_k - q_k)^2$ | $[0, 2]$ 유계; 정확한 소프트맥스 야코비안 역전파 $J_p^\top (2(p - q))$ |
| **`SphericalScore`** | $\mathcal{L}_{\text{sph}} = 1 - \frac{\langle q, p \rangle}{\|p\|_2}$ | 정확한 소프트맥스 야코비안 역전파를 갖는 스케일 정규화 코사인 점수 |
| **`CalibratedHybrid`** | $w_{\text{log}} \mathcal{L}_{\text{log}} + w_{\text{brier}} \mathcal{L}_{\text{brier}} + w_{\text{sph}} \mathcal{L}_{\text{sph}} + w_m \mathcal{L}_{\text{margin}}$ | 적정 보정 항과 매끄러운 리스트와이즈 분리를 결합 |

### 매끄러운 리스트와이즈 마진 (`TreeListwiseMarginLoss`) 및 고정 기준 KL 앵커

$K \ge 2$개 후보 중 정답 클래스 $y$에 대해 $u_k = s_k / \tau$, $M_{-y} = \operatorname{logsumexp}_{k \neq y}(u_k)$라 두면 마진 손실은 다음과 같습니다.

$$\mathcal{L}_{\text{margin}}(u, y) = \operatorname{softplus}\!\left(m + M_{-y} - u_y\right) = \ln\!\left(1 + \exp(m + M_{-y} - u_y)\right)$$

소프트 타깃 $q$의 경우 $\sum_{y: q_y > 0} q_y \mathcal{L}_{\text{margin}}(u, y)$를 평가합니다.

선택적 고정 기준 점수 $r$이 `kl_coef`($\beta_{\text{KL}} \ge 0$)와 함께 주어지면 정책 점수와 기준 점수가 동일한 온도 $\tau$를 공유하므로, $s = r + c\mathbf{1}$일 때 항등적으로 $\mathrm{KL}(p_\theta \| p_{\text{ref}}) = 0$이 성립합니다.

$$\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{scoring}} + \beta_{\text{KL}} \sum_{k=1}^{K} p_k \left(\ln p_k - \ln p_{\text{ref},k}\right), \qquad \frac{\partial \mathrm{KL}}{\partial u_j} = p_j \left((\ln p_j - \ln p_{\text{ref},j}) - \mathrm{KL}(p_\theta \| p_{\text{ref}})\right)$$

### 정확한 트라이 간선 역전파 (`tree_path_calibrated_step`)

간선 로그 확률 $z_e$를 갖는 트라이 간선 $e$를 공유하는 다중 토큰 후보에 대해 다음 연쇄 법칙이 성립합니다.

$$s_k = \sum_{e \in \operatorname{path}(k)} z_e \quad\Longrightarrow\quad \frac{\partial \mathcal{L}_{\text{total}}}{\partial z_e} = \sum_{k:\, e \in \operatorname{path}(k)} \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k}$$

모든 손실 구성 요소가 상수 평행이동 $s \mapsto s + c\mathbf{1}$에 불변이므로 $\sum_{k=1}^K \frac{\partial \mathcal{L}_{\text{total}}}{\partial s_k} = 0$이며, 모든 $K$개 후보가 공유하는 루트 접두사 간선에는 자동으로 정확히 `0.0`의 기울기가 전달됩니다.

### 엄밀 적정 유계 RL 보상 (`rlcd_reward_from_outcome`)

온폴리시 RLVR/RLCD 롤아웃 트레이너(`GrpoTrainer`, `AgenticGrpoTrainer`)를 위해 `rlcd_reward_from_outcome(probs, target_class, rule)`은 확률 벡터를 $[0, 1]$ 범위의 유계 엄밀 적정 보상으로 매핑합니다. 이 보상의 참 분포 $q^*$ 하 기댓값은 $p = q^*$에서 유일하게 최대화됩니다.

- `LogScore`: $1 + \ln(\max(p_y, 10^{-12})) / (-\ln 10^{-12})$
- `BrierScore`: $1 - \frac{1}{2}\sum_k (p_k - \mathbf{1}[k = y])^2$
- `SphericalScore`: $p_y / \|p\|_2$
- `CalibratedHybrid`: 엄밀 적정성을 보존하기 위해 마진 항을 제외한 적정 항들의 볼록 가중 정규화 평균

---

## 7. 종단간 실행 흐름 및 7개 언어 호출 매트릭스

```mermaid
sequenceDiagram
    autonumber
    participant Model as 정책 / 서빙 로짓
    participant L5 as Layer 5 DecisionRuntime
    participant Gate as EscalationPolicy
    participant L6 as Layer 6 RLCD 목적함수

    Model->>L5: 컨텍스트 로짓 또는 트라이 간선 로그 확률
    L5->>L5: CandidateSuffixTrie + TemperatureScaler
    L5->>Gate: DecisionOutput (probs, margin, entropy)
    Gate-->>Model: FastAccept 또는 EscalateSystem2
    Model->>L6: candidate_scores, ref_scores, target
    L6-->>Model: total_loss, d_logits / d_edge_log_probs, rlcd_reward
```

| 언어 | Layer 5 의사결정 채점 및 보정 | Layer 5 에스컬레이션 게이트 | Layer 6 RLCD 손실 및 보상 |
| :--- | :--- | :--- | :--- |
| **Rust** | `synop_serve::{CandidateSuffixTrie, DecisionPrimitive, DecisionRuntime, compute_calibration_metrics, TemperatureScaler::fit_from_logits}` | `EscalationPolicy::evaluate`, `DecisionGateTelemetry` | `synop_framework::{calibrated_decision_loss, tree_path_calibrated_step, rlcd_reward_from_outcome, evaluate_calibrated_batch}` |
| **Python** | `synop.serve.score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop.serve.evaluate_escalation_gate` | `synop.rl.calibrated_decision_loss`, `synop.rl.rlcd_reward` |
| **TypeScript** | `serve.scoreDecisionCandidates`, `serve.computeCalibrationMetrics`, `serve.fitTemperatureNewton` | `serve.evaluateEscalationGate` | `rl.calibratedDecisionLoss`, `rl.rlcdReward` |
| **C99** (`synop_c_*.h`) | `synop_serve_score_decision_candidates`, `synop_serve_compute_calibration_metrics`, `synop_serve_fit_temperature_newton` | `synop_serve_evaluate_escalation_gate` | `synop_rl_calibrated_decision_loss`, `synop_rl_rlcd_reward` |
| **C++20** (`synop/*.hpp`) | `synop::serve::score_decision_candidates`, `compute_calibration_metrics`, `fit_temperature_newton` | `synop::serve::evaluate_escalation_gate` | `synop::rl::calibrated_decision_loss`, `synop::rl::rlcd_reward` |
| **C# / Unity** | `synop_c_serve.h` 대상 P/Invoke (`SynopServeCalibrationMetrics`, `SynopServeDecisionSummary`) | `synop_serve_evaluate_escalation_gate` 대상 P/Invoke (`SynopServeEscalationResult`) | `synop_c_rl.h` 대상 P/Invoke (`SynopRlCalibratedLossResult`) |
| **Java 23 / KMP** | `synop_c_serve.h` 대상 Panama FFM `MethodHandle` (`StructLayout` 검증 완료) | `synop_serve_evaluate_escalation_gate` 대상 Panama FFM | `synop_c_rl.h` 대상 Panama FFM (`SynopRlCalibratedLossResult`) |
| **Go (cgo)** | `synop.ScoreDecisionCandidates`, `synop.ComputeCalibrationMetrics`, `synop.FitTemperatureNewton` | `synop.EvaluateEscalationGate` | `synop.CalibratedDecisionLoss`, `synop.RlcdReward` |

:::details C99 ABI 고정 레이아웃 POD 및 규칙 상수
| 심볼 / 상수 | 정확한 크기 / 값 | 헤더 | 필드 / 의미 |
| :--- | :---: | :--- | :--- |
| `SynopServeCalibrationMetrics` | `56 B` (`align 8`) | `synop_c_serve.h` | `sample_count`, `accuracy`, `mean_confidence`, `ece`, `mce`, `brier_score`, `nll` |
| `SynopServeDecisionSummary` | `48 B` (`align 8`) | `synop_c_serve.h` | `best_index`, `confidence`, `margin`, `entropy`, `normalized_entropy`, `expected_score` |
| `SynopServeEscalationResult` | `32 B` (`align 8`) | `synop_c_serve.h` | `fast_accepted`, `reason_bits`, `_pad[6]`, `confidence`, `margin`, `normalized_entropy` |
| `SynopRlCalibratedLossResult` | `80 B` (`align 8`) | `synop_c_rl.h` | `total_loss`, `scoring_loss`, `nll`, `brier`, `spherical`, `margin_loss`, `kl_anchor`, `confidence`, `predicted_class`, `is_correct`, `_pad0[7]` |
| `SYNOP_RL_SCORING_*` | `0..3` (`LOG`, `BRIER`, `SPHERICAL`, `HYBRID`) | `synop_c_rl.h` | `synop_rl_calibrated_decision_loss` 및 `synop_rl_rlcd_reward`에 전달되는 `uint32_t` 규칙 태그 |
| `SYNOP_SERVE_ESCALATE_*` | `1<<0 .. 1<<3` | `synop_c_serve.h` | `SynopServeEscalationResult.reason_bits`에 채워지는 비트마스크 플래그 |
:::

---

## 8. 핵심 참고 논문 및 구현 객체 매핑

본 문서에서 다룬 보정 의사결정·선택적 에스컬레이션·RLCD 목적함수의 상세한 이론 유도 및 수식 정리와 교차 참조는 [논문 레퍼런스 백과사전: RL · 정렬 · 증류 · RLCD](papers-rl-alignment-distillation-and-rlcd.html)에서 확인할 수 있습니다.

| SynOP 구현 객체 / 함수 | 계층 | 핵심 원천 논문 | 출처 / arXiv |
| :--- | :---: | :--- | :--- |
| `ProperScoringRule` (`LogScore`, `BrierScore`, `SphericalScore`), `rlcd_reward_from_outcome` | L6 | Gneiting & Raftery (2007), *Strictly Proper Scoring Rules, Prediction, and Estimation* | JASA 102(477):359–378 |
| `compute_calibration_metrics` (`ECE`, `MCE`, `Brier`, `NLL`), `TemperatureScaler::fit_from_logits` | L5 | Guo, Pleiss, Sun & Weinberger (2017), *On Calibration of Modern Neural Networks* | ICML 2017 · `arXiv:1706.04599` |
| `EscalationPolicy`, `EscalationDecision`, `EscalationReason` | L5 | Geifman & El-Yaniv (2017), *Selective Classification for Deep Neural Networks* | NeurIPS 2017 · `arXiv:1705.08500` |
| `GrpoTrainer`, `AgenticGrpoTrainer` (RLVR/RLCD 온폴리시 롤아웃 기반) | L6 | Shao et al. / DeepSeek-AI (2024), *DeepSeekMath: Pushing the Limits of Mathematical Reasoning in Open Language Models* | `arXiv:2402.03300` |
| `DecisionPrimitive`, `DecisionRuntime`, `CandidateSuffixTrie` (보정 확률 기반 정렬·판정 탐지) | L5 | Guo, Liu, Deng, Li et al. (2026), *Just Ask Jev: Reinforcement Learning for Calibrated Decisions as a Zero-Shot Detector of AI Alignment Failures* | `arXiv:2609.29429` |
| `calibrated_decision_loss`, `TreeListwiseMarginLoss`, `tree_path_calibrated_step` | L6 | Gao & Wang (2026), *OpenJev-RLCD: A Working RLCD Implementation* | `arXiv:2609.38850` |

---

**관련 가이드**: [04 — 모델 및 고처리량 서빙](../guides/04-models-and-serving.html) · [05 — 범용 RL 및 사후 학습](../guides/05-universal-rl-and-post-training.html) · [08 — 다중 언어 네이티브 연동 및 게임·모바일 엔진](../guides/08-polyglot-interop-and-engines.html) · [논문 레퍼런스 백과사전: RL · 정렬 · 증류 · RLCD](papers-rl-alignment-distillation-and-rlcd.html)
