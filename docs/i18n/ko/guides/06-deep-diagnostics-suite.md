# 06 — 심층 진단 스위트 (`synop-inspect`)

잘못 구현된 커스텀 역전파 규칙, 발산하거나 소실되는 레이어 야코비안(Jacobian), 그래디언트 스파이크, FP8 오버플로, 비결정적 커널과 같은 침묵성 수치 버그는 며칠 치의 연산 자원을 허비하게 만듭니다.

**SynOP 심층 진단 스위트**(`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **외부 크레이트 0개**)는 **전체 6개 언어**(Rust, Python, TypeScript, C99/C++20, C#/Unity, Java 23 / KMP)에서 수학적으로 엄밀한 실시간 내부 진단을 제공합니다.

---

## 1. 아키텍처 개요

```mermaid
flowchart TD
    M["모델 / 커스텀 연산 / 학습 스텝"] --> JL["JacobianLens<br/>정밀 Jacobi SVD &amp; 행렬-프리<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>전방 1차 / 중앙 2차 /<br/>Richardson 4차 / O(1) Adjoint /<br/>헤시안 대칭성 / 결정성"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectral/StableRank<br/>FP8 &amp; BF16 헤드룸<br/>Update-to-Weight &amp; Welford 스파이크"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown 리포트"]
    DS --> HTML["단독 실행 인터랙티브 SVG HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(프레임워크 트레이너 훅)"]
```

---

## 2. `JacobianLens` — 스펙트럼 및 동역학적 등거리성(Dynamical Isometry) 분석

국소 선형 민감도 $J = \frac{\partial f(x)}{\partial x}$ 를 분석하여 신호 전파의 소실/폭발 및 조건 불량(ill-conditioning)을 진단합니다:

- **정밀 Jacobi SVD**: 소형/중형 레이어에서는 JVP 및 유한차분 프로빙으로 전체 야코비안을 실체화하여 정확한 특잇값 $\sigma_1 \ge \dots \ge \sigma_r$, 조건수 $\kappa = \sigma_1 / \sigma_r$, 프로베니우스 노름(Frobenius norm), 유효 랭크(effective rank), 안정 랭크(stable rank) $\|J\|_F^2 / \|J\|_2^2$ 를 계산합니다.
- **행렬-프리(Matrix-Free) 대규모 스펙트럼 분석**: $J$ 전체를 실체화하기 어려운 고차원 레이어를 위해 다음 기법을 제공합니다:
  - **Hutchinson 대각합 추정기** (Rademacher/Gaussian 프로브)로 $\|J\|_F^2 = \mathrm{tr}(J^\top J)$ 추정
  - JVP 및 VJP 클로저를 이용한 **Rayleigh-Ritz / 거듭제곱 반복법(Power Iteration)**으로 최대 특잇값 $\sigma_{\max}$ 계산
- **다층 동역학적 등거리성 프로파일**: 깊은 잔차/어텐션 스택을 통과하는 동안 신호 분산이 $1.0$ 부근으로 유지되는지 확인하기 위해 깊이별 특잇값 분포를 추적합니다.
- **방향별 민감도 맵**: 출력 민감도에 가장 크게 영향을 미치는 입력 좌표를 식별합니다.

---

## 3. `GradientChecker` — 4모드 수치 및 수반(Adjoint) 검증

해석적 역전파 패스(`autograd` 또는 커스텀 커널)를 수학적 정밀도로 검증합니다:

| 모드 | 수식 / 방법 | 절단 오차 | 적합한 용도 |
| :--- | :--- | :--- | :--- |
| **`Forward1st`** | $\frac{f(x + h e_i) - f(x)}{h}$ | $O(h)$ | 초고속 기본 건전성 스모크 체크 |
| **`Central2nd`** | $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ | $O(h^2)$ | 표준 프로덕션 `gradcheck` |
| **`Richardson4th`** | $\frac{4 D_c(h/2) - D_c(h)}{3}$ | **$O(h^4)$** | 민감한 커널(Softmax, RMSNorm, RoPE, SDE)의 고정밀 검증 |
| **`O(1)` VJP–JVP 수반 테스트** | $\langle \mathrm{JVP}(v), u \rangle \stackrel{?}{=} \langle v, \mathrm{VJP}(u) \rangle$ | 머신 $\epsilon$ | **임의로 큰 텐서**(100만+ 파라미터)를 단 $O(1)$ 회 순전파/역전파로 검증 |

추가 내장 검사:
- **헤시안 대칭성 및 `gradgradcheck` (HVP)**: $v^\top H w = w^\top H v$ 대칭성과 2차 유한차분을 검증합니다.
- **비트 단위 결정성 검사**: 반복 실행을 통해 숨겨진 레이스 컨디션이나 비결정적 원자 리덕션을 탐지합니다.

---

## 4. `NormChecker` — 다중 노름, 정밀도 헤드룸 및 스파이크 탐지

외부 의존성 없이 텐서, 가중치, 그래디언트, 옵티마이저 업데이트의 건전성을 추적합니다:

- **다중 노름 지표**: $L_1$, $L_2$, $L_\infty$, RMS, 비유한값 개수(`NaN`/`Inf`), 0 비율, **2D 스펙트럼 노름 $\sigma_{\max}$** 및 **안정 랭크(Stable Rank)**.
- **저정밀도 헤드룸(Headroom)**:
  - `FP8 E4M3` 최대 유한 포화 비율 (`FP8_E4M3_MAX_FINITE = 448.0`)
  - `BF16` 비정규수(subnormal) / 언더플로 위험도 (`BF16_MIN_NORMAL`)
- **최적화 비율 및 신호 흐름**:
  - **그래디언트 대 가중치 비율** ($\|\nabla W\|_2 / \|W\|_2$)
  - **업데이트 대 가중치 비율** ($\|\Delta W\|_2 / \|W\|_2$, 정상 구간은 일반적으로 $10^{-4} \sim 10^{-2}$)
  - **인접 레이어 흐름 비율** ($\|a_{\ell+1}\|_2 / \|a_\ell\|_2$)
- **온라인 Welford 스파이크 경보**: 4차 `OnlineWelfordState`로 스텝별 노름의 이동 평균/분산을 추적하고, 급격한 z-score 스파이크 발생 시 `Warn` / `Critical` 진단을 발생시킵니다.

---

## 5. `DiagnosticsSuite` & `DiagnosticsCallback`

학습 스텝 전반의 `JacobianLens`, `GradientChecker`, `NormChecker` 스냅샷을 집계하여 다음 형식으로 내보냅니다:

- 자동화된 CI 게이트 및 텔레메트리 수집용 **RFC 8259 JSON** (`to_json()`)
- 실험 로그 및 PR 요약용 **Markdown** (`to_markdown()`)
- **단독 실행 인터랙티브 SVG HTML** (`to_html()`) — 외부 JS/CDN 의존성이 전혀 없으며 `_repr_html_()`을 통해 Jupyter에 인라인 렌더링됩니다.
- **`DiagnosticsCallback`**: SFT/RL/사전학습 실행 중 스텝 단위 자동 모니터링을 위한 플러그형 `synop-framework` 트레이너 콜백입니다.

---

## 6. Python 빠른 시작

```python
from synop.inspect import (
    JacobianLens,
    GradientChecker,
    NormChecker,
    DiagnosticsSuite,
)

# 1. Richardson 4th-order finite-difference gradient check
gc = GradientChecker(method="richardson4th", eps=1e-4, rtol=1e-6, atol=1e-8)
report = gc.check_scalar(
    fn=lambda x: sum(v * v * v for v in x),
    analytic_grad=lambda x: [3.0 * v * v for v in x],
    x=[0.5, -1.2, 0.8],
)
assert report["passed"] and report["max_rel_err"] < 1e-9

# 2. Exact Jacobian SVD & dynamical isometry
jl = JacobianLens()
spec = jl.analyze_dense_jacobian([[2.0, 0.0], [0.0, 0.5]])
print("singular_values:", spec["singular_values"], "cond:", spec["condition_number"])

# 3. Norm health + FP8 headroom + Welford spike detection
nc = NormChecker()
norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], rows=2, cols=2)

# 4. Unified suite -> JSON / Markdown / Interactive SVG HTML
suite = DiagnosticsSuite()
suite.record_step(step=1, grad_check=report, norm_layers={"fc1": norms})
html_dashboard = suite.to_html()
```
