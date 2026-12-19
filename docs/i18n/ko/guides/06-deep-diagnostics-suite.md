# 06 — 심층 진단 스위트 (`synop-inspect`)

잘못된 커스텀 역전파 규칙, 폭주하거나 소실되는 레이어 야코비안, 그래디언트 스파이크, FP8 E4M3 포화, BF16 비정규화 수 언더플로, 비결정적 원자적 리덕션 같은 침묵하는 수치 버그는 손실 곡선이 눈에 띄게 폭발하기 전까지 수일 치의 클러스터 연산 자원을 낭비합니다.

**SynOP 심층 진단 스위트**(`crates/synop-inspect`, `#![forbid(unsafe_code)]`, **외부 크레이트 0개**, 결정론적 L0 `PhiloxRng` 프로브)는 ML 엔지니어에게 **6개 언어 전체**(Rust, Python, TypeScript, C99/C++20, C#/Unity IL2CPP, Java 23 Panama FFM / KMP)에서 수학적으로 엄밀한 실시간 내부 점검 기능을 제공합니다.

---

## 1. 아키텍처 개요

```mermaid
flowchart TD
    M["모델 / 커스텀 연산자 / 학습 스텝"] --> JL["JacobianLens<br/>정확한 Jacobi SVD 및 행렬 비생성<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>전진 1차 / 중앙 2차 /<br/>Richardson 4차 / O(1) 수반 /<br/>헤시안 대칭 / 결정론"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectral/StableRank<br/>FP8 및 BF16 여유도<br/>업데이트-가중치 비율 및 Welford 스파이크"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown 리포트"]
    DS --> HTML["독립 실행형 인터랙티브 SVG HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(프레임워크 트레이너 훅)"]
```

모든 진단 모듈은 `synop-model`에 대한 상향 의존성 제로, 외부 BLAS/LAPACK 의존성 제로 상태로 엄격하게 **레이어 3b**에 위치하므로, 커스텀 CUDA 커널 단위 테스트, PyTorch/SynOP 사전학습 루프, Unreal Engine C++20 런타임, CI 풀 리퀘스트 게이트 어디에서나 정확히 동일한 수학적 검증기를 실행할 수 있습니다.

---

## 2. `JacobianLens` — 스펙트럼 기하학 및 동역학적 등거리성

레이어 $f: \mathbb{R}^{n} \to \mathbb{R}^{m}$에 대해 국소 선형 사상 $J = \frac{\partial f(x)}{\partial x} \in \mathbb{R}^{m \times n}$은 순전파 신호 전파와 역전파 그래디언트 흐름을 모두 지배합니다. `JacobianLens`는 두 가지 실행 모드를 자동으로 지원합니다(`analyze_dynamical_isometry`에서는 $\min(m, n) \le 32$인 레이어에 정확한 SVD를 사용하고, 더 큰 레이어는 행렬 비생성 프로빙으로 매끄럽게 전환합니다).

### 정확한 Jacobi SVD vs 행렬 비생성 무작위 프로빙

| 모드 | 알고리즘 및 비용 | 수식 | 사용 시점 |
| :--- | :--- | :--- | :--- |
| **정확한 실체화 + 순환 Jacobi SVD** | `exact_jacobian_from_jvp`($n$회 JVP 호출), `exact_jacobian_from_vjp`($m$회 VJP 호출), 또는 2차 중앙 유한차분(`exact_jacobian_from_fd`)으로 $J$를 실체화합니다. 더 작은 그람 행렬($n \le m$이면 $J^\top J$, 아니면 $J J^\top$)에 순수 Rust `f64` 순환 Jacobi 고유값 솔버(최대 128 스윕)를 실행합니다. 비용: 메모리 $O(mn)$, SVD $O(\min(m,n)^3)$. | $\sigma_i = \sqrt{\lambda_i(J^\top J)}$ (기계 정밀도까지 정확) | 소·중형 연산자, 커스텀 활성화, 단위 테스트, $\min(m,n) \le 32$인 레이어 |
| **행렬 비생성 Hutchinson + 부분공간 Rayleigh-Ritz** | $J$를 절대 실체화하지 않습니다. `hutchinson_probes`(기본값 `32`)개의 결정론적 `PhiloxRng` Rademacher 프로브 $z_r \in \{-1, +1\}^n$를 2패스 수정 Gram-Schmidt 부분공간 반복(`power_iters=32`, `top_k=8`, 오버샘플링 `+2`) + Rayleigh-Ritz 투영과 결합합니다. 비용: JVP/VJP 호출 $O(P + \text{iters} \cdot (k + 2))$, 메모리 $O((m+n)k)$. | $\widehat{\|J\|_F^2} = \frac{1}{P}\sum_{r=1}^{P} \|J z_r\|_2^2$ (대각 행렬에서는 정확함!), $J^\top J$ 위 Rayleigh-Ritz로 상위 $k$개 특잇값 $\hat{\sigma}_1 \ge \dots \ge \hat{\sigma}_k$ 추출 | 고차원 어텐션 블록, MLP, ResBlock, 디퓨전 UNet ($d \ge 256$) |

### `JacobianSpectrumReport`, 동역학적 등거리성 및 민감도 맵 해석 방법

| 필드 / 메트릭 | 수식 | 건강한 범위 및 해석 |
| :--- | :--- | :--- |
| `sigma_max` ($\sigma_{\max}$) | $\|J\|_2 = \max_{\|v\|_2=1} \|Jv\|_2$ | 블록당 $1.0$ 부근이 이상적; `< vanishing_threshold`(`1e-3`)이면 이득 소실, `> exploding_threshold`(`1e2`)이면 이득 폭주 경고 |
| `sigma_min` ($\sigma_{\min}$) | $J$의 최소 특잇값 | `0`에 가까우면 특정 입력 방향에 영공간(nullspace) / 정보 손실이 존재함 |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10`이 이상적; `> ill_conditioned_threshold`(`1e4`)이면 1차 옵티마이저 수렴이 극심하게 저하됨 |
| `mean_squared_gain_chi1` ($\chi_1$) | $\|J\|_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | **동역학적 등거리성 목표**: $\chi_1 \approx 1.0$일 때 깊이에 걸쳐 활성화 및 그래디언트 분산이 보존됨 |
| `stable_rank` | $\|J\|_F^2 / \sigma_{\max}^2 \in [1, \min(m, n)]$ | 수치 랭크의 연속 대리 지표; 표현 붕괴 시 `1.0` 부근으로 급락(`rank_collapse_ratio = 0.15`) |
| `effective_rank` | $\exp\!\big(-\sum_i p_i \ln p_i\big)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | 제곱 특잇값 스펙트럼의 섀넌 엔트로피; 용량이 얼마나 고르게 활용되는지 추적 |
| `cumulative_log_gain` | $\sum_{\ell=0}^{L} \ln \sigma_{\max}^{(\ell)}$ | `DynamicalIsometryProfile` 내부: 등거리 스택에서는 `0` 부근 유지; `worst_vanishing_layer`, `worst_exploding_layer`, `worst_rank_collapse_layer`를 정확히 지목 |
| `SensitivityMap` | 열 노름 $\|J_{\cdot, j}\|_2$, 행 노름 $\|J_{i, \cdot}\|_2$ | `sensitivity_from_matrix`가 `top_influential_inputs` 순위를 매겨 지름길 피처나 죽은 출력 채널을 드러냄 |

### `JacobianLensConfig` 기본값 및 실전 워크스루

| 파라미터 | 기본값 | 역할 |
| :--- | :--- | :--- |
| `power_iters` | `32` | $J^\top J$에 대한 부분공간 반복 스윕 횟수(상위 특잇값이 촘촘히 몰려 있으면 `48–64`로 상향) |
| `top_k` | `8` | 행렬 비생성 모드에서 추출할 상위 특잇값 개수(내부적으로 `+2` 오버샘플링) |
| `hutchinson_probes` | `32` | $\widehat{\|J\|_F^2}$ 추정을 위한 결정론적 `PhiloxRng` Rademacher 프로브 수($\chi_1$ 분산을 줄이려면 `64–128`로 상향) |
| `seed` | `0x51A0_7AC0` | 반복 진단 스냅샷이 비트 단위로 동일하도록 보장하는 재현 가능 L0 Philox 시드 |
| `vanishing_threshold` | `1e-3` | `DynamicalIsometryProfile`과 `DiagnosticsSuite`에서 $\sigma_{\max} < 10^{-3}$인 레이어 표시 |
| `exploding_threshold` | `1e2` | $\sigma_{\max} > 10^2$인 레이어를 이득 폭주로 표시 |
| `ill_conditioned_threshold` | `1e4` | $\kappa = \sigma_{\max} / \sigma_{\min} > 10^4$인 레이어 표시 |
| `rank_collapse_ratio` | `0.15` | $\text{stable\_rank} / \min(m, n) < 0.15$인 레이어 표시 |

**깊은 스택(32–128 트랜스포머 레이어)을 위한 실전 경험 법칙:**
초기화 시점(스텝 0)과 워밍업 직후(스텝 500)에 `analyze_dynamical_isometry`를 실행합니다. 등거리 잔차 네트워크에서는 각 블록의 `log_sigma_max`가 `0.0` 부근(예: $[-0.1, +0.15]$)에 머물러 `total_log_gain`이 $\pm 30$(이는 $e^{\pm 30} \approx 10^{\pm 13}$ 그래디언트 스케일링에 해당합니다!)으로 발산하지 않고 유계로 유지됩니다. 소형 라우팅/게이팅 헤드에는 `sensitivity_from_matrix`를 사용하여 단일 입력 좌표가 출력 분산을 독점하지 않는지 확인합니다.

```python
from synop.inspect import JacobianLens

lens = JacobianLens(power_iters=40, top_k=4, hutchinson_probes=64, seed=42)
profile = lens.analyze_dynamical_isometry([
    ("embed", 4, 4, lambda v: [1.0 * x for x in v], lambda u: [1.0 * y for y in u]),
    ("bottleneck", 4, 4, lambda v: [1e-4 * x for x in v], lambda u: [1e-4 * y for y in u]),
    ("mlp_block", 4, 4, lambda v: [250.0 * x for x in v], lambda u: [250.0 * y for y in u]),
    ("lm_head", 4, 4, lambda v: [0.95 * x for x in v], lambda u: [0.95 * y for y in u]),
])
assert profile["worst_vanishing_layer"] == 1  # bottleneck
assert profile["worst_exploding_layer"] == 2  # mlp_block

# Pinpoint which input dimensions drive output changes:
sens = JacobianLens.sensitivity_from_matrix([1.0, 0.0, 3.0, 0.0, 2.0, 4.0], out_dim=2, in_dim=3, top_k=2)
print("Top influential input indices:", sens["top_influential_inputs"])  # [(2, 5.0), (1, 2.0)]
```

---

## 3. `GradientChecker` — 4모드 수치 및 수반 검증

커스텀 역전파 커널의 미세한 부호 오류, 누락된 연쇄 법칙 계수, 잘못된 리덕션 스트라이드는 크래시를 일으키지 않고 모델 품질을 조용히 저하시킵니다. `GradientChecker`는 스칼라 그래디언트(`check_scalar_grad`), 전체 야코비안(`check_jacobian`), 행렬 비생성 수반(`check_adjoint_vjp_jvp`), 2차 HVP(`check_hessian_symmetry`, `check_gradgrad`), 그리고 비트 단위 결정론(`check_determinism`)을 모두 검증합니다.

### 4가지 검증 모드의 완전한 유도 및 비교

1. **`Forward1st`** — $O(h)$ 절단 오차 (기본값 `eps = 1e-6`):
   $$D_f(h) = \frac{f(x + h e_i) - f(x)}{h} = f'(x_i) + \frac{h}{2} f''(x_i) + O(h^2)$$
   $n + 1$회의 순전파 평가가 필요합니다. 빠른 스모크 검사에 유용하지만 $10^{-5}$ 수준의 미세한 커널 버그를 절단 오차와 구분하지 못합니다.

2. **`Central2nd`** — $O(h^2)$ 절단 오차 (기본값 `eps = 1e-4`):
   $$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$
   $2n$회의 순전파 평가가 필요합니다. 대칭 섭동이 모든 짝수 차수 테일러 항($f''$, $f^{(4)}$, $\dots$)을 상쇄합니다.

3. **`Richardson4th` (기본값)** — $O(h^4)$ 절단 오차 (기본값 `eps = 1e-3`):
   $D_c(h)$와 $D_c(h/2)$의 $O(h^2)$ 항을 상쇄하는 Richardson 외삽 1단계를 적용합니다.
   $$D_R(h) = \frac{4\, D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$
   $4n$회의 평가로 $O(h^2)$와 $O(h^3)$ 오차를 모두 제거합니다!

   > **IEEE-754 `f64`에서 왜 `h = 1e-4 .. 1e-3`가 `h = 1e-7`보다 압도적으로 정확한가:**
   > 전체 수치 오차는 **절단 오차**와 **부동소수점 상쇄 반올림 오차**의 합입니다.
   > $$E_{\text{total}}(h) \approx C_{\text{trunc}}\, h^p + C_{\text{round}}\, \frac{\epsilon_{\text{mach}}}{h}, \qquad \epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$$
   > $E_{\text{total}}(h)$를 최소화하면 $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$을 얻습니다. `Central2nd`($p=2$)에서는 $h^* \approx 6 \times 10^{-6}$(최고 정확도 $\sim 10^{-11}$)인 반면, `Richardson4th`($p=4$)에서는 $h^* \approx 7 \times 10^{-4}$(최고 정확도 **$\sim 10^{-13}$**!)입니다. $h = 10^{-7}$을 선택하면 더 작은 $h^4$로 얻는 이득은 없으면서 $f(x+h) - f(x-h)$의 치명적 유효숫자 상쇄로 7자리를 통째로 잃게 됩니다. Softmax, LogSumExp, RMSNorm, RoPE, SDE 로그 확률처럼 곡률이 큰 연산자를 검증할 때는 항상 `eps=1e-4..1e-3`의 `Richardson4th`를 사용하십시오.

4. **`O(1)` 행렬 비생성 VJP–JVP 수반 테스트** (`check_adjoint_vjp_jvp`):
   유한차분은 $O(n)$회 순전파가 필요하므로 1천만 파라미터 어텐션이나 MoE 커널에는 사용할 수 없습니다. 전치의 정의에 따라 **임의의** 무작위 입력 탄젠트 $v \in \mathbb{R}^n$과 출력 코탄젠트 $u \in \mathbb{R}^m$에 대해 다음 항등식이 성립해야 합니다.
   $$\langle \mathrm{JVP}(v),\; u \rangle = \langle J v,\; u \rangle \stackrel{?}{=} \langle v,\; J^\top u \rangle = \langle v,\; \mathrm{VJP}(u) \rangle$$
   결정론적 `PhiloxRng` 쌍 `adjoint_probes = 16`개를 실행하면 아무리 거대한 커스텀 커널이라도 **$O(1)$회의 순전파 + 역전파 호출**만으로 부동소수점 기계 엡실론 수준까지 검증할 수 있습니다!

### 모드 선택 빠른 참조

| 모드 | 순전파/역전파 호출 수 | 절단 오차 | 기본 `eps` | 최적 활용 사례 |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$회 순전파 | $O(h)$ | `1e-6` | 프로토타이핑 중 빠른 스모크 테스트 |
| `Central2nd` | $2n$회 순전파 | $O(h^2)$ | `1e-4` | 소·중형 연산자의 표준 `gradcheck` |
| `Richardson4th` | $4n$회 순전파 | **$O(h^4)$** | `1e-3` | 곡률이 큰 연산자(Softmax, RMSNorm, RoPE, SDE)의 고정밀 검증 |
| `check_adjoint_vjp_jvp` | $16$회 JVP + $16$회 VJP | 기계 $\epsilon$ | 해당 없음 | 프로덕션 규모 레이어($10^5\text{–}10^8$ 파라미터)의 $O(1)$ 검증 |

### 통과/실패 허용 오차 및 2차·결정론 검사

- **원소별 통과 기준**: $|a_i - n_i| \le \text{atol} + \text{rtol} \cdot |n_i|$ (기본값 `rtol = 1e-4`, `atol = 1e-5`)이며, `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst`, `non_finite_count`를 보고합니다.
- **헤시안 대칭성 (`check_hessian_symmetry`)**: HVP 클로저와 `adjoint_probes`개의 무작위 쌍으로 $u^\top (H v) \stackrel{?}{=} v^\top (H u)$를 검사합니다. 잘못된 이중 역전파·2차 미분 규칙을 즉시 잡아냅니다.
- **그래디언트의 그래디언트 (`check_gradgrad`)**: 설정된 스텐실(`Forward1st` / `Central2nd` / `Richardson4th`)로 방향 $v$를 따른 $\nabla f(x + t v)$의 유한차분과 해석적 방향 헤시안-벡터 곱 $H(x)v$를 비교 검증합니다.
- **비트 단위 결정론 (`check_determinism`)**: `eval_fn`을 `determinism_trials = 4`회 호출하고 원시 IEEE-754 비트 패턴(`f64::to_bits`)을 비교하여 `bitwise_deterministic`, `max_drift`, `non_finite_count`, `subnormal_count`를 보고합니다. 비결정적 GPU `atomicAdd` 리덕션이나 미초기화 버퍼를 잡아냅니다.

```python
from synop.inspect import GradientChecker

gc = GradientChecker(method="richardson4th", eps=1e-3, rtol=1e-6, atol=1e-8)

# Second-order checks: Hessian symmetry + directional HVP (gradgradcheck)
# For f(x) = 0.5 * (2*x0^2 + 2*x0*x1 + 5*x1^2), H = [[2, 1], [1, 5]]
h_sym = gc.check_hessian_symmetry(dim=2, hvp_fn=lambda v: [2.0 * v[0] + v[1], v[0] + 5.0 * v[1]])
assert h_sym["passed"]

gg = gc.check_gradgrad(
    x=[0.4, -0.7], v=[1.0, -0.5],
    analytic_hvp=[2.0 * 1.0 + (-0.5), 1.0 + 5.0 * (-0.5)],
    grad_fn=lambda pt: [2.0 * pt[0] + pt[1], pt[0] + 5.0 * pt[1]],
)
assert gg["passed"]

# Bitwise determinism & subnormal audit
det = gc.check_determinism(eval_fn=lambda: [0.125, -2.5, 1.0])
assert det["bitwise_deterministic"] and det["non_finite_count"] == 0
```

---

## 4. `NormChecker` — 다중 노름, 정밀도 여유도 및 Welford 스파이크 경보

`NormChecker`(`crates/synop-inspect/src/norm_checker.rs`)는 레이어당 $O(1)$ 메모리로 매 학습 스텝의 가중치, 그래디언트, 활성화 및 옵티마이저 업데이트를 검사합니다.

### 단일 텐서 메트릭 (`compute_tensor_norms`의 `TensorNormMetrics`)

| 메트릭 | 수학적 정의 | 진단 목적 |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm` | $\sum |x_i|$, $\sqrt{\sum x_i^2}$, $\max |x_i|$ | 전체 에너지, 희소성 대비 밀집 크기, 최대 이상치 |
| `rms_norm` | $\sqrt{\frac{1}{N} \sum x_i^2}$ | 폭이 다른 레이어 간에도 직접 비교 가능한 차원 정규화 스케일 |
| `crest_factor` | $L_\infty / \max(\text{RMS}, \epsilon)$ | 이상치 뾰족도; `15.0`에서 경고, `50.0`에서 치명(양자화 및 어텐션 로짓 폭발 예측) |
| `zero_fraction` | $\frac{1}{N} \sum \mathbb{1}[x_i = 0]$ | 죽은 ReLU / 붕괴된 LoRA / 마스킹된 채널 탐지 (`dead_fraction_warn = 0.5`) |
| `subnormal_fraction` | IEEE-754 `f32` 비정규화 수 비율 | 정밀도 손실 및 CPU/GPU 저속 경로 성능 함정 탐지 |
| `nan_count`, `pos_inf_count`, `neg_inf_count` | 정확한 비유한 원소 수 (`has_non_finite`) | 요약 생성을 중단하지 않으면서 즉시 `Critical` 소견 발생 |
| `fp8_e4m3_headroom_db` | $20 \log_{10}\!\big(\frac{448.0}{\max(L_\infty, \epsilon)}\big)$ | `FP8_E4M3_MAX_FINITE = 448.0` 이하의 dB 여유도; **음수 = FP8 오버플로/포화!** |
| `bf16_min_normal_margin` | $\log_{10}\!\big(\frac{\min_{x_i \neq 0}|x_i|}{2^{-126}}\big)$ | `BF16_MIN_NORMAL = f32::MIN_POSITIVE` 대비 자릿수 여유; **음수 = BF16 언더플로 위험!** |
| `spectral_norm` & `stable_rank` | $\sigma_{\max}(W)$ (20회 멱반복) & $\|W\|_F^2 / \sigma_{\max}^2$ | `matrix_shape = (rows, cols)` 전달 시 계산; 가중치 랭크 붕괴 및 립시츠 성장 추적 |

### 스텝 수준 레이어 비율, 흐름 및 4차 온라인 Welford 스파이크 (`observe_step`)

정렬된 레이어(`weights`, 선택적 `grads`, `activations`, `updates`, `weight_shape`)를 `observe_step(step, layers, grad_clip_threshold)`에 전달하면 다음이 계산됩니다.

1. **그래디언트-가중치 비율** ($\|\nabla W\|_2 / \|W\|_2$): `grad_weight_ratio_warn = 1.0`에서 경고, `grad_weight_ratio_critical = 10.0`에서 치명.
2. **업데이트-가중치 비율** ($\|\Delta W\|_2 / \|W\|_2$): 대표적인 Karpathy/DeepMind 안정성 지표로 **건강한 구간은 통상 $10^{-4}\text{–}10^{-2}$**입니다. `NormCheckerConfig`는 `update_weight_ratio_min = 1e-5` 미만(동결/과소 스텝 레이어)에서 경보, `update_weight_ratio_max = 1e-2` 초과에서 경고, `update_weight_ratio_critical = 1e-1` 초과(스텝 크기가 파라미터 스케일을 압도)에서 치명 소견을 냅니다.
3. **인접 레이어 그래디언트 흐름 비율** (`LayerFlowRatio`): 유한 그래디언트를 가진 연속 레이어 사이의 $\|\nabla_{\text{from}}\|_2 / \max(\|\nabla_{\text{to}}\|_2, \epsilon)$를 계산하여 `[layer_flow_ratio_min = 1e-2, layer_flow_ratio_max = 1e2]` 밖에서 경고(및 `[1e-3, 1e3]` 밖에서 `Critical`)를 발생시키며, 선택적 `activation_norms` 모니터링과 함께 순전파/역전파 감쇠를 포착합니다.
4. **온라인 Welford 스파이크 탐지**: 각 레이어의 그래디언트 $L_2$ 노름에 대해 `path_id`별 4차 `OnlineWelfordState` 스트리밍 평균·분산을 유지합니다. 워밍업 이후 $|g_t - \mu| / \sigma > \text{z\_score\_spike\_threshold}$(`NormChecker` 기본값 `4.0`, `DiagnosticsCallback` 기본값 `4.5`)인 스텝이 나타나면 정확한 `grad_norm_z_score`와 함께 `Warn` 소견을 방출합니다.
5. **클립 포화 추적**: 레이어별 `clip_saturated`와 스텝 누적 `clip_saturation_rate` / `global_clip_saturation_rate()`를 기록합니다. 지속적인 포화율이 `> 50%`라면 학습률이나 손실 스케일링이 매 스텝 그래디언트 클리퍼와 충돌하고 있다는 신호입니다.

### `NormCheckerConfig` 임계값 요약

| 설정 필드 | 기본값 | 심각도 트리거 |
| :--- | :--- | :--- |
| `update_weight_ratio_min` / `_max` / `_critical` | `1e-5` / `1e-2` / `1e-1` | `[1e-5, 1e-2]` 밖이면 `Warn`, `1e-1` 초과 시 `Critical` |
| `grad_weight_ratio_warn` / `_critical` | `1.0` / `10.0` | `1.0` 초과 시 `Warn`, `10.0` 초과 시 `Critical` |
| `crest_factor_warn` / `_critical` | `15.0` / `50.0` | `15.0` 초과 시 `Warn`, `50.0` 초과 시 `Critical` |
| `layer_flow_ratio_min` / `_max` | `1e-2` / `1e2` | `[1e-2, 1e2]` 밖이면 `Warn`, `[1e-3, 1e3]` 밖이면 `Critical` |
| `dead_fraction_warn` | `0.5` | 정확한 0 비율이 `50%`를 초과하면 `Warn` |
| `z_score_spike_threshold` | `4.0` | 레이어별 Welford 그래디언트 $L_2$ z-score가 `4.0σ`를 초과하면 `Warn` |
| `spectral_power_iters` / `eps` | `20` / `1e-12` | 2D $\sigma_{\max}$ 정확도 및 0 나눗셈 방지 하한 제어 |

```python
from synop.inspect import NormChecker

nc = NormChecker(z_score_spike_threshold=4.0)
for step in range(1, 8):
    scale = 25.0 if step == 7 else 1.0  # simulate a sudden step-7 gradient spike
    rep = nc.observe_step(
        step=step,
        layers=[
            {"path_id": 0, "layer_name": "attn.q_proj", "weights": [0.5, -0.3, 0.2, 0.4],
             "weight_shape": (2, 2), "grads": [0.02 * scale, -0.01 * scale, 0.01 * scale, 0.02 * scale]},
            {"path_id": 1, "layer_name": "mlp.down", "weights": [0.4, 0.1, -0.5, 0.3],
             "weight_shape": (2, 2), "grads": [0.01, -0.02, 0.01, -0.01]},
        ],
        grad_clip_threshold=1.0,
    )
print("Step 7 findings:", rep["findings"])
print("Adjacent flow ratios:", rep["flow_ratios"])
print("Global clip saturation rate:", nc.global_clip_saturation_rate())
```

---

## 5. `DiagnosticsSuite` 및 `DiagnosticsCallback`

`DiagnosticsSuite`는 `NormChecker`, `JacobianLens`, `GradientChecker` 출력을 **외부 의존성 없는 내보내기 도구**를 갖춘 단일 `DiagnosticsSnapshot`으로 통합합니다.

- **RFC 8259 JSON (`to_json()` / `export_json()`)**: 엄격하게 규격을 준수하는 JSON으로, 비유한 부동소수점(`NaN`, `±Inf`)은 `null`로 직렬화하되 정확한 `nan_count` / `pos_inf_count` 정수는 그대로 보존합니다. CI 회귀 게이트에 이상적입니다.
  ```json
  {
    "step": 100,
    "model_name": "transformer_7b",
    "summary": {
      "critical_count": 0, "warn_count": 1, "info_count": 0, "has_critical": false,
      "norm_layer_count": 32, "jacobian_layer_count": 8,
      "grad_check_count": 2, "grad_check_passed_count": 2
    },
    "norm_report": { "step": 100, "global_param_l2": 42.1, "global_grad_l2": 0.85, "layers": [], "flow_ratios": [] },
    "jacobian_layers": [],
    "grad_checks": [],
    "findings": []
  }
  ```
- **GitHub-Flavored Markdown (`to_markdown()` / `export_markdown()`)**: PR 코멘트, 실험 로그, Slack/GitHub Actions 요약에 바로 붙여넣을 수 있습니다.
- **독립 실행형 인터랙티브 SVG HTML (`to_html()` / `export_html()` + Python `_repr_html_()`)**: 외부 JS나 CDN 링크가 전혀 없어 어떤 브라우저에서도 오프라인으로 열리며 Jupyter 노트북 안에서 자동으로 인라인 렌더링됩니다!
- **`DiagnosticsCallback` (`synop-framework`)**: 임의의 레이어 6 트레이너(`SftTrainer`, `GrpoTrainer`, `PpoTrainer`, `DpoTrainer`, `EnvPpoTrainer` 등)에 바로 연결합니다. `DiagnosticsCallbackConfig { model_name, every_n_steps, max_history, spike_z_threshold, stop_on_critical }`를 구성하거나, `DiagnosticsCallback::with_probe(cfg, probe_fn)`를 연결해 $N$스텝마다 전체 `JacobianLens` / `NormChecker` 스냅샷을 주입할 수 있습니다.
- **자동화 CI 게이트 패턴**: 10스텝 스모크 테스트 끝에 `to_json()`을 파싱하여 `summary.has_critical == true` 또는 `summary.grad_check_passed_count < summary.grad_check_count`이면 파이프라인을 실패 처리합니다. 다중 노드 런을 시작하기 *전에* 깨진 커스텀 커널, NaN, FP8 오버플로를 사전에 차단할 수 있습니다.

---

## 6. 6개 언어 전체 실행 가능 완전 예제

### 1. Python (`synop.inspect`)
```python
import json, math
from synop.inspect import JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite

# 1. Richardson 4th-order gradient check + O(1) VJP-JVP adjoint test
gc = GradientChecker(method="richardson4th", eps=1e-3, rtol=1e-6, atol=1e-8)
g_rep = gc.check_scalar_grad(
    x=[0.5, -1.2, 0.8],
    analytic_grad=[3.0 * v * v for v in [0.5, -1.2, 0.8]],
    f=lambda x: sum(v * v * v for v in x),
)
assert g_rep["passed"] and g_rep["max_rel_err"] < 1e-9

adj = gc.check_adjoint_vjp_jvp(
    in_dim=3, out_dim=2,
    jvp_fn=lambda v: [2.0 * v[0] - v[1], v[1] + 3.0 * v[2]],
    vjp_fn=lambda u: [2.0 * u[0], -u[0] + u[1], 3.0 * u[1]],
)
assert adj["passed"]

# 2. Exact Jacobian SVD + matrix-free spectral analysis
spec = JacobianLens.analyze_exact_matrix([3.0, 0.0, 4.0, 0.0, 0.0, 2.0], out_dim=3, in_dim=2)
assert math.isclose(spec["sigma_max"], 5.0, rel_tol=1e-12)

# 3. NormChecker standalone + DiagnosticsSuite unified dashboard (renders inline in Jupyter!)
nc = NormChecker()
t_norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], matrix_shape=(2, 2))
print("FP8 headroom (dB):", t_norms["fp8_e4m3_headroom_db"], "spectral:", t_norms["spectral_norm"])

suite = DiagnosticsSuite(model_name="demo_mlp")
suite.observe_layer(step=1, path_id=0, layer_name="fc1", weights=[0.1, -0.4, 1.2, 0.8],
                    shape=(2, 2), grads=[0.01, -0.02, 0.03, 0.01], updates=[1e-4, -2e-4, 3e-4, 1e-4])
suite.record_jacobian(path_id=0, layer_name="fc1", spectrum_dict=spec)
suite.record_grad_check(path_id=0, name="cubic_loss", report_dict=g_rep)
assert not suite.has_critical
payload = json.loads(suite.to_json())
html = suite.to_html()  # also returned by suite._repr_html_() in Jupyter
```

### 2. Rust (`synop_inspect` + `DiagnosticsCallback`)
```rust
use std::sync::Arc;
use synop_framework::{DiagnosticsCallback, DiagnosticsCallbackConfig};
use synop_inspect::{
    DiagnosticsSnapshot, FiniteDiffMethod, GradCheckConfig, GradientChecker,
    JacobianLens, JacobianLensConfig, LayerNormInput, NormChecker, NormCheckerConfig,
};

let gc = GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
let rep = gc.check_scalar_grad(&[0.5, -1.2], &[0.75, 4.32], |x| Ok(x.iter().map(|v| v * v * v).sum()))?;
assert!(rep.passed);

let spec = JacobianLens::analyze_exact_matrix(&[3.0, 0.0, 4.0, 0.0, 0.0, 2.0], 3, 2)?;
let mut nc = NormChecker::new(NormCheckerConfig::default())?;
let norm_rep = nc.observe_step(1, &[LayerNormInput::new(0, "fc1", &[0.1, -0.4, 1.2, 0.8])
    .with_weight_shape(2, 2).with_grads(&[0.01, -0.02, 0.03, 0.01])], Some(1.0))?;

let snap = DiagnosticsSnapshot::new(1, "demo_mlp").with_norm_report(norm_rep);
let _json = snap.to_json();
let _cb = DiagnosticsCallback::with_probe(DiagnosticsCallbackConfig::default(),
    Arc::new(move |step, _metrics| Some(DiagnosticsSnapshot::new(step as u64, "demo_mlp"))));
```

### 3. TypeScript (`@synop/core` Node-API v9)
```ts
import { JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite } from "@synop/core";

const spec = JacobianLens.analyzeExactMatrix([4.0, 0.0, 0.0, 0.9, 0.0, 1.2], 3, 2);
const gc = new GradientChecker({ method: "richardson4th", eps: 1e-3, rtol: 1e-6, atol: 1e-8 });
const gRep = gc.checkScalarGrad([0.5, -1.2], [0.75, 4.32], (x) => x.reduce((a, v) => a + v ** 3, 0));
const tNorm = new NormChecker().computeTensorNorms([0.1, -0.4, 1.2, 0.8], [2, 2]);

using suite = new DiagnosticsSuite("ts_model");
suite.observeLayer("fc1", [0.1, -0.4, 1.2, 0.8], { shape: [2, 2], grads: [0.01, -0.02, 0.03, 0.01] });
const html: string = suite.toHtml();
```

### 4. C++20 (`synop/diagnostics.hpp`, `-fno-exceptions` 완전 호환)
```cpp
#include "synop/diagnostics.hpp"
using namespace synop::diagnostics;

// 1. 4th-order Richardson gradient check + matrix-free O(1) adjoint check
const double x[2] = {0.5, -1.2}, grad[2] = {0.75, 4.32};
auto gc = grad_check_scalar(x, grad, [](std::span<const double> pt) {
    return pt[0]*pt[0]*pt[0] + pt[1]*pt[1]*pt[1];
}, FiniteDiffMethod::Richardson4th, 1e-3, 1e-6, 1e-8);

auto adj = grad_check_adjoint(
    2, 2,
    [](std::span<const double> v, std::span<double> y) { y[0] = 2.0*v[0]; y[1] = 3.0*v[1]; },
    [](std::span<const double> u, std::span<double> g) { g[0] = 2.0*u[0]; g[1] = 3.0*u[1]; });

if (gc.has_value() && gc->info.passed != 0 && adj.has_value() && adj->passed != 0) {
    auto suite = DiagnosticsSuite::create("cpp_model");
    if (suite.has_value()) {
        const float w[4] = {0.1f, -0.4f, 1.2f, 0.8f};
        const float g[4] = {0.01f, -0.02f, 0.03f, 0.01f};
        (void)suite->observe_layer(1, 0, "fc1", w, 2, 2, g);
        auto json = suite->export_json(); // RFC 8259 JSON, zero C++ exceptions
    }
}
```

### 5. C# / Unity (`SynOP.Inspect`)
```csharp
using SynOP.Inspect;
using SynOP.Safety;

var spec = JacobianLens.AnalyzeExactMatrix(new[] { 3.0, 0.0, 0.0, 0.0, 4.0, 0.0 }, 2, 3).Unwrap();
var gc = GradientChecker.CheckScalarGrad(
    new[] { 0.5, -1.2 }, new[] { 0.75, 4.32 },
    (ReadOnlySpan<double> pt, out double v) => { v = pt[0]*pt[0]*pt[0] + pt[1]*pt[1]*pt[1]; return SynopStatus.Ok; },
    method: FiniteDiffMethod.Richardson4th, eps: 1e-3, rtol: 1e-6, atol: 1e-8).Unwrap();

using var suite = DiagnosticsSuite.Create("unity_policy").Unwrap();
suite.ObserveLayer(
    step: 1, pathId: 0, layerName: "policy_head",
    weights: new[] { 0.1f, -0.4f, 1.2f, 0.8f }, rows: 2, cols: 2,
    grads: new[] { 0.01f, -0.02f, 0.03f, 0.01f }).Unwrap();
string html = suite.ExportHtml().Unwrap();
```

### 6. Java 23 Panama FFM (`rs.synop.diagnostics.Diagnostics`)
```java
import rs.synop.diagnostics.*;
import rs.synop.diagnostics.Diagnostics.*;

JacobianSpectrum spec = JacobianLens.analyzeExactMatrix(
    new double[]{5.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.5}, 3, 3).unwrap();
TensorNormMetrics norms = NormChecker.computeTensorNorms(
    new float[]{0.1f, -0.4f, 1.2f, 0.8f}, 2, 2, 20).unwrap();

try (DiagnosticsSuite suite = DiagnosticsSuite.create("jvm_model").unwrap()) {
    suite.observeLayer(1L, 0, "fc1", new float[]{0.1f, -0.4f, 1.2f, 0.8f}, 2, 2,
        new float[]{0.01f, -0.02f, 0.03f, 0.01f}, null, 1.0).unwrap();
    String json = suite.exportJson().unwrap();
    String html = suite.exportHtml().unwrap();
}
```

---

## 7. 진단 트리아지 치트 시트

학습이 정체되거나 발산하거나 예상치 못한 그래디언트가 나올 때마다 아래 빠른 참조 표를 활용합니다.

| 관측 증상 | 확인할 메트릭 / 도구 | 추정 근본 원인 | 구체적 해결책 |
| :--- | :--- | :--- | :--- |
| 새 커스텀 연산자에서 손실이 즉시 정체됨 | `GradientChecker::check_adjoint_vjp_jvp` 및 `check_scalar_grad` (`Richardson4th`) | 커스텀 VJP의 부호 반전, 전치 누락, 리덕션 스케일 누락 | `adjoint`가 기계 $\epsilon$을 통과하고 `Richardson4th`가 `< 1e-8`을 통과할 때까지 역전파 공식 수정 |
| 깊은 네트워크가 상위 레이어만 학습되고 초기 레이어가 동결됨 | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) 및 `NormChecker::flow_ratios` | 병목 또는 잔차 분기에서 $\sigma_{\max} \ll 1$ 또는 $\chi_1 \ll 1$ | 직교/muP 초기화로 전환, Pre-LN / RMSNorm 추가, 또는 잔차 분기를 $1/\sqrt{2L}$로 스케일링 |
| 수백 스텝 정상 학습 후 갑작스러운 `NaN` 발생 | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | 어텐션 로짓 이상치 또는 FP8 E4M3 포화 (`> 448.0`) | QK-Norm / 로짓 소프트 캡핑 활성화, SmoothQuant 채널 균등화 적용, `VerifiedGrads::clip_and_verify` 추가 |
| 학습이 진동하며 가중치가 심하게 표류함 | `update_to_weight_ratio > 1e-2` (또는 `> 1e-1` 치명) 및 `clip_saturation_rate > 0.5` | 학습률이 너무 높거나 AdamW 워밍업이 너무 짧음 | 피크 LR을 2–3배 낮추고 워밍업을 늘려 `update_to_weight_ratio`가 $10^{-4}\text{–}10^{-2}$ 구간에 안착하는지 확인 |
| BF16 / 혼합 정밀도에서 조용한 정밀도 손실 발생 | `bf16_min_normal_margin < 0` 또는 증가하는 `subnormal_fraction` | 미세한 그래디언트·손실 값이 BF16 비정규화 수나 0으로 소실 | `GradScaler` 동적 손실 스케일링 활성화 또는 누산기·로그 확률 리덕션을 `f32`로 유지 |
| 표현 / LoRA 붕괴 (출력 다양성 급감) | `stable_rank` / `effective_rank`가 `1.0`으로 급락, `zero_fraction > 0.5` | 과도한 가중치 감쇠, 죽은 ReLU 유닛, 또는 랭크-1 그래디언트 지배 | ReLU를 SiLU/GELU로 교체, 정규화·편향의 가중치 감쇠 하향, `GradConflictAnalyzer`로 상충 태스크 점검 |
| 동일한 시드로 실행했는데 손실 곡선이 매번 달라짐 | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | 비결정적 GPU `atomicAdd`, 시드 없는 드롭아웃, 또는 레이스 컨디션 | 결정론적 리덕션 커널을 켜고 모든 확률 연산에 L0 `PhiloxRng` 시드 전달 |
| 2차 옵티마이저 / MAML / 메타 그래디언트가 발산함 | `GradientChecker::check_hessian_symmetry` 및 `check_gradgrad` | 비대칭이거나 오래된 2차 HVP 그래프 (`u^T H v != v^T H u`) | 1차 연산 그래프를 올바르게 보존하고 학습 전 HVP 대칭성을 `< 1e-6` 수준으로 검증 |
