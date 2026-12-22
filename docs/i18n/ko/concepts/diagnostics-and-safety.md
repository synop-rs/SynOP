# 종합 진단 도구: 기울기 폭발·LLM 엔트로피·DType/기기/OS 미지원 제어와 `JacobianLens`

:::tldr
- **해결하는 문제** | 딥러닝·LLM 실행이 무너지는 원인은 역전파 수식 오류뿐 아니라 **기울기 폭발·소실**, **`NaN`/`Inf`·오버플로**, **LLM 출력 엔트로피 붕괴·로짓 폭주**, **GPU 세대별 DType 충돌**, **기기 미지원 ISA 명령어**, **OS 미지원 시스템 콜·라이브러리 부재**까지 전 계층에 걸쳐 있습니다.
- **통합 설계** | SynOP은 `synop-inspect`(`NormChecker`, `LogitEntropyForensics`, `GradientChecker`, `JacobianLens`, 포렌식 분석기), `synop-dist`(`DTypeCompatibilityResolver`), `synop-hal`(`GpuArchProfile`), `synop-pal`(OS 추상화·동적 `dlopen` 폴백)을 하나의 **종합 오류·호환성 제어 체계**로 묶습니다.
- **런타임·언어 지원** | `synop-inspect` 전역 `#![forbid(unsafe_code)]`, Kahan 보정 내적, 결정론적 `PhiloxRng` 프로브, `DiagnosticsSuite`(JSON/Markdown/HTML 리포트), **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6개 개발용 언어 동등 지원.
:::

---

## 1. 먼저 알아둘 핵심 용어

- **기울기 폭발 / 소실 (Gradient Exploding / Vanishing)**: 역전파를 거치며 계층별 기울기 노름(`||∇W||₂`)이 지수적으로 커져 가중치가 발산하거나, 반대로 `0`에 가까워져 앞단 계층이 학습되지 않는 현상입니다. 인접 계층 비율(`layer_flow_ratio`)과 누적 로그 이득($\sum \ln \sigma_{\max}$)으로 조기 탐지합니다.
- **클리핑 포화 (Clip Saturation)**: 기울기 폭발을 막으려 `clip_grad_norm`을 걸었지만, 대부분의 스텝에서 기울기가 상한선에 걸려 방향 정보가 뭉개지는 상태입니다(`global_clip_saturation_rate`).
- **파고율 (Crest Factor, $L_\infty / \text{RMS}$)**: 텐서의 절댓값 최댓값을 RMS 크기로 나눈 비율입니다. 특정 채널에 소수의 거대한 이상치(outlier)가 튀면 평균·분산은 정상처럼 보여도 `FP8`(`448.0`)·`FP16` 양자화가 즉시 무너집니다.
- **온라인 Welford z-score 스파이크**: 전체 히스토리를 메모리에 쌓지 않고 $O(1)$ 메모리로 평균과 분산을 갱신하면서, 현재 스텝의 기울기 노름이 평상시 분포에서 $4\sigma$ 이상 튀었는지 실시간 감지하는 통계 기법입니다.
- **유한차분 (`Richardson4th`) & 수반성 (Adjointness)**: 입력을 작은 보폭 $h$로 흔든 수치 미분(`Richardson4th`: 오차 $O(h^4)$)과 쌍대성 항등식 $\langle Jv, u \rangle = \langle v, J^\top u \rangle$을 통해 자동미분 구현 자체에 버그가 없는지 검증합니다.
- **특잇값·조건수·안정 랭크 (`JacobianLens`)**: 야코비안 $J$의 특잇값 $\{\sigma_i\}$로 조건수 $\kappa = \sigma_{\max}/\sigma_{\min}$, 평균 제곱 이득 $\chi_1 = \|J\|_F^2/\text{in\_dim}$, 안정 랭크 $\|J\|_F^2/\sigma_{\max}^2$를 측정해 표현 붕괴(rank collapse)와 초기 발산을 학습 전에 진단합니다.

---

## 2. 현장에서 반복되는 종합 오류 축과 SynOP의 통합 제어

실무 딥러닝·LLM 시스템이 실패하거나 성능이 정체되는 과거 오류 요소들은 아래 **9가지 축**으로 수렴합니다. SynOP은 각 축마다 전용 감지기·사전 가드·안전 폴백을 분리 배치해 어느 계층에서든 조용한 손상을 차단합니다.

| 과거 반복 오류 축 | 현상 및 위험 | SynOP 감지기 / 제어 장치 및 기본 기준 |
| :--- | :--- | :--- |
| **`NaN` / `Inf` / 오버플로** | 한 스텝의 `NaN`이 `AdamW` 모멘텀과 전체 가중치로 전염 | `DeviceNumericStatus` 4B 래치 + `push_non_finite_warning` / `push_overflow_warning` (`stderr`/콜백) |
| **기울기 폭발 · 소실 · 스파이크** | 로스 `NaN` 발산 또는 앞단 계층 학습 정지 | `NormChecker`: `grad_weight_ratio` (`warn=1.0`, `critical=10.0`), `layer_flow_ratio` (`[1e-2, 1e2]`), Welford `z_score_spike_threshold=4.0` |
| **갱신 과다 / 정체 · 클리핑 포화** | LR이 너무 크거나 작음, 클리핑에 계속 걸려 방향 손실 | `update_weight_ratio` (`||ΔW||₂/||W||₂`, 건강 `[1e-5, 1e-2]`, 위험 `1e-1`), `global_clip_saturation_rate` |
| **LLM 출력 엔트로피 붕괴 · 로짓 폭주** | 반복 출력/과신 붕괴, 균일 분포 퇴화, `exp(88.7)` `f32` 오버플로, 어텐션 싱크 | `analyze_logit_entropy`(`LogitEntropyConfig`: `overflow_logit_threshold=80.0`, `low=0.02`, `high=0.98`, `z_loss_mean`, `perplexity`), `analyze_attention_weights`, `analyze_moe_routing` |
| **이상치(Outlier) & 저정밀도 붕괴** | `FP8 E4M3`(`448.0`) 클리핑, `BF16` 언더플로, 죽은 뉴런 | `crest_factor` (`warn=15.0`, `critical=50.0`), `dead_fraction_warn=0.5`, `ActivationDistributionProbe`, `QuantSensitivityForensics` |
| **멀티태스크 충돌 · 낮은 SNR · 과적합** | 서로 다른 태스크 기울기 상쇄, 마이크로배치 잡음 과다 | `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `ParamMatrixSpectralAnalyzer`(Heavy-Tail / MP), Linear CKA / Procrustes |
| **역전파 구현 버그 · 랭크 붕괴** | 전치 오류, 마스크 누락, 스케일 실수, 표현 차원 축소 | `GradientChecker`(`Richardson4th` $O(h^4)$, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`, `f64::to_bits` 결정론) + `JacobianLens` |
| **DType 오류 · 이종 클러스터 충돌** | Volta `BF16` 실패, `CUDA < 12.8` NVFP4 실패, `NCCL < 2.24` FP8 에러 | `DTypeCompatibilityResolver`(`RuntimeSystemProfile`, `AutoFallback`/`StrictError`, 와이어 `BF16` 승격, `recommend_grad_scaler`) — 상세: [하드웨어·CUDA·NCCL DType 호환성 가드](hardware-dtype-compatibility-guard.html) |
| **기기·OS 미지원 명령어 및 라이브러리** | SM100/SM120에 Hopper `wgmma` 실행, 비-x86 AVX2 JIT, `libnccl.so.2` 부재, 비-Unix `mmap` | `GpuArchProfile::supports_flash_attention_version()`, `synop-pal` `DynamicLib`/`LibrarySearchPolicy`, 비-Unix 파일 읽기 폴백, 비-x86 안전 인터프리터 폴백 — 상세: [OS PAL과 동적 `dlopen`](os-pal-and-dynamic-dlopen.html) |

> **핵심 연결**:
> - **LLM 엔트로피·로짓 감시(`ext.rs`)**: `analyze_logit_entropy()`는 안정화된 log-sum-exp로 위치별 섀넌 엔트로피(`normalized_entropy = H / ln(V)`), 퍼플렉시티, Top-1/Top-2 마진, `z_loss_mean`, `overflow_risk_positions`(`|logit| > 80.0`)를 함께 산출해 **과신 붕괴(`<= 0.02`)·무작위 퇴화(`>= 0.98`)·소프트맥스 오버플로**를 조기에 잡아냅니다.
> - **기기·OS 미지원 사전 차단**: 실행 전에 `GpuArchProfile`이 SM 세대별 미지원 ISA(`wgmma` vs `tcgen05`/TMEM vs `sm_120` 블록 스케일)를 걸러내고, `synop-pal`과 `synop-graph`(`x86_jit.rs`)는 OS/CPU가 지원하지 않는 `mmap`·`dlopen`·`AVX2+FMA` 명령어를 호출하기 전에 안전 폴백 경로로 우회합니다.

---

## 3. 핵심 구조

:::cards
- **실시간 건전성 감시 (`norm_checker.rs`, `telemetry_reports.rs`)** | `NormChecker`가 계층별 `L2`/`L_inf`/`RMS`/파고율/죽은 원소 비율/인접 계층 흐름 비율/클리핑 포화율/Welford 스파이크를 추적하고 `NaN`/`Overflow` 경고를 즉시 발행
- **가중치·기울기·양자화 포렌식 (`param_grad.rs`, `ext.rs`)** | `GradConflictAnalyzer`(태스크 간 기울기 충돌), `GradScaleAndSnrAnalyzer`(SNR), `ParamMatrixSpectralAnalyzer`(MP/Heavy-Tail), `QuantSensitivityForensics`, `RepresentationSimilarityProbe`(Linear CKA/Procrustes)
- **자동미분 무결성 검증 (`grad_checker.rs`)** | `Richardson4th`($O(h^4)$ 유한차분), Kahan 내적 기반 행렬-프리 JVP/VJP 수반성 검사(`16`쌍), 헤시안 대칭성 검사, 비트 단위 결정론(`4`회)
- **야코비안 스펙트럼 & 통합 리포트 (`jacobian_lens.rs`, `diagnostics.rs`)** | `min(in, out) <= 32`이면 정확 순환 Jacobi SVD, 초과 시 Hutchinson + 2패스 MGS 부분공간 반복 자동 전환; `DiagnosticsSuite`가 JSON/Markdown/HTML 스냅샷 생성
:::

```mermaid
flowchart TD
    TRAIN["학습 / 추론 요청 (모델, DType, 타깃 기기, OS)"]:::copper
    GATE["사전 가드: GpuArchProfile + DTypeCompatibilityResolver + synop-pal"]:::slate
    NORM["NormChecker: 폭발/소실, 파고율, 죽은 원소, Welford 스파이크"]:::copper
    LLM["LLM 엔트로피·라우팅: analyze_logit_entropy, attention_weights, moe_routing"]:::copper
    ALERT["telemetry_reports: NaN/Inf/오버플로 경고 및 48B 텔레메트리"]:::slate
    FOR["포렌식: GradConflict, SNR, Heavy-Tail, 양자화 민감도, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4), 수반성, 헤시안, 결정론"]:::teal
    JL["JacobianLens: Jacobi SVD 또는 Hutchinson+MGS (chi_1, stable_rank)"]:::teal
    SUITE["DiagnosticsSuite: SeverityLevel 판정 및 JSON/MD/HTML 리포트"]:::copper

    TRAIN --> GATE
    GATE --> NORM
    GATE --> LLM
    GATE --> FOR
    GATE --> GC
    GATE --> JL
    NORM --> ALERT
    LLM --> ALERT
    NORM --> SUITE
    LLM --> SUITE
    ALERT --> SUITE
    FOR --> SUITE
    GC --> SUITE
    JL --> SUITE
```

---

## 4. 기존 방식과 차이

:::compare
- **단순 손실 곡선 · 수동 `print(grad.norm())`** | 손실이 `NaN`으로 터진 뒤에야 문제를 인지합니다. 어느 계층에서 파고율이 `50`을 넘었는지, `FP8` 한계(`448.0`)에 닿았는지, 멀티태스크 기울기가 충돌하는지, 자동미분 전치가 틀렸는지 원인을 분리하지 못합니다.
- **SynOP `synop-inspect` 종합 진단 체계** | 실시간 런타임 감시(`NormChecker` + `NaN`/오버플로 경고), 통계·양자화 포렌식(`param_grad.rs` + `ext.rs`), `O(h^4)` 자동미분 검증(`GradientChecker`), 스펙트럼 진단(`JacobianLens`)을 하나의 `DiagnosticsSuite` 리포트로 통합합니다.
:::

---

## 5. 실행 흐름과 6개 개발용 언어 매핑

:::steps
1. **개발·이식 직후 정확성 검증 (`GradientChecker`)**: 새 커널이나 계층을 붙이면 `Richardson4th`(`eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`)와 `check_adjoint_vjp_jvp`(프로브 `16`쌍), `check_determinism_and_finiteness`(`4`회)를 먼저 통과시킵니다.
2. **학습 시작 전 초기화 건전성 점검 (`JacobianLens`)**: `analyze_dynamical_isometry()`로 계층별 $\sigma_{\max}$, $\kappa$, $\chi_1$, 안정 랭크를 확인해 소실(`worst_vanishing_layer`)·폭발(`worst_exploding_layer`)·랭크 붕괴(`worst_rank_collapse_layer`)를 미리 잡습니다.
3. **매 학습 스텝 실시간 모니터링 (`NormChecker` + 경고)**: `observe_step()`으로 `grad_weight_ratio`, `update_weight_ratio`, `crest_factor`, `layer_flow_ratio`, `global_clip_saturation_rate`, 온라인 Welford z-score 스파이크를 감시하고, `NaN`/오버플로 발생 시 즉시 경고 콜백·`stderr` 로그를 남깁니다.
4. **심층 포렌식 및 리포트 내보내기 (`ext.rs` + `DiagnosticsSuite`)**: 양자화 전에는 `ActivationDistributionProbe`와 `QuantSensitivityForensics`로 이상치 채널을 찾고, 결과를 `to_json()`/`to_markdown()`/`to_html()`로 저장합니다.
5. **6개 개발용 언어 동등 호출**: `NormChecker`, `GradientChecker`, `JacobianLens`, `DiagnosticsSuite`는 C99 ABI(`synop_c_inspect.h`)를 통해 **Rust · Python(`synop.inspect`) · TypeScript(`synop-node`) · C99/C++20(`synop/inspect.hpp`) · C#/Unity(`SynOP.Inspect`) · Java 23(`rs.synop.inspect`)** 6개 언어 모두에서 동일하게 사용할 수 있습니다.
:::

---

## 6. 현재 제약과 주의점

- **비평활 지점 유한차분 한계**: `ReLU`, `abs`, `max`의 꺾인 점($x = 0$) 근처에서는 `Richardson4th` 4점 스텐실이 서로 다른 기울기 구간에 걸쳐 수치 미분 오차가 커질 수 있습니다.
- **저정밀도(`FP16`/`BF16`) 유한차분**: 기계 엡실론이 큰 정밀도에서는 상쇄 오차가 지배적이므로, 기울기 정밀 검증은 반드시 `f64` 누적 경로(`synop-inspect` 기본값)로 실행합니다.
- **행렬-프리 스펙트럼 추정 분산**: `min(in, out) > 32`에서 쓰는 Hutchinson + 2패스 MGS는 확률적 근사이므로, 좁은 특잇값 스파이크를 정밀 추적할 때는 `hutchinson_probes`·`power_iters`를 높여야 합니다.

---

:::details 구현 명세 (`NormChecker` 기본 임계값 · `Richardson4th` 유도 · `JacobianLens` 파라미터)

**1. 중앙 2차 vs `Richardson4th` 외삽** ($t = h$와 $t = h/2$ 결합으로 $O(h^2)$ 항 소거):

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

최적 보폭은 `Central2nd`가 $h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$인 반면, `Richardson4th`는 $h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$로 IEEE 754 치명적 상쇄 구간에서 멀리 떨어진 안전한 `eps = 1e-3`을 사용합니다.

**2. 주요 기본 임계값 및 상수 (`norm_checker.rs` / `grad_checker.rs` / `jacobian_lens.rs`)**

| 구성 요소 / 임계값 | 의미 | 기본값 |
| :--- | :--- | :--- |
| `update_weight_ratio` (`min`/`max`/`critical`) | 파라미터 갱신 비율 `\|\|ΔW\|\|₂ / \|\|W\|\|₂` | `1e-5` / `1e-2` / `1e-1` |
| `grad_weight_ratio` (`warn`/`critical`) | 기울기-가중치 비율 `\|\|∇W\|\|₂ / \|\|W\|\|₂` | `1.0` / `10.0` |
| `crest_factor` (`warn`/`critical`) | 이상치 파고율 `L_inf / RMS` | `15.0` / `50.0` |
| `layer_flow_ratio` (`min`/`max`) | 인접 계층 기울기 노름 전파 비율 | `1e-2` / `1e2` |
| `dead_fraction_warn` | 정확히 `0`인 죽은 원소 비율 경고 | `0.5` |
| `z_score_spike_threshold` | 온라인 Welford 기울기 스파이크 경보 | `4.0` |
| `FP8_E4M3_MAX_FINITE` / `BF16_MIN_NORMAL` | 동적 범위 여유도 기준 | `448.0` / `2^-126` |
| `LogitEntropyConfig` (`overflow` / `low` / `high`) | LLM 로짓 폭주 및 섀넌 엔트로피 붕괴·퇴화 | `80.0` / `0.02` / `0.98` |
| `FiniteDiffMethod::Richardson4th` | 기본 4점 유한차분 스텐실 | `eps = 1e-3`, `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | Kahan 내적 기반 수반성 프로브 | `adjoint_probes = 16`, `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | 정확 Jacobi SVD vs 행렬-프리 전환 | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| `vanishing` / `exploding` / `ill_conditioned` / `rank_collapse` | `JacobianLens` 경보 기준 | `1e-3` / `1e2` / `1e4` / `0.15` |
| `HwTelemetrySample` | 모노토닉 타이밍·VRAM 워터마크 POD | `48B` (`align 8`, 무동기화 링 버퍼) |
:::
