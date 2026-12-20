# Richardson 4차 유한차분과 `JacobianLens`

:::tldr
- **목표** | `Richardson4th` 유한차분, 행렬-프리 JVP/VJP 수반성 검사, `JacobianLens` 스펙트럼 프로파일링으로 해석적 자동미분을 2차 오차 한계 너머까지 검증합니다.
- **파이프라인** | `GradientChecker`(`Richardson4th` `O(h^4)`, `check_adjoint_vjp_jvp`, `check_hessian_symmetry`) -> `JacobianLens`(`min(in, out) <= 32`이면 정확 순환 Jacobi SVD, 초과 시 Hutchinson + MGS 부분공간 반복).
- **보장** | `synop-inspect` 전역 `#![forbid(unsafe_code)]`, Kahan 보정 내적, 결정론적 `PhiloxRng` 프로브, 기울기 소실·폭발·랭크 붕괴 조기 감지.
:::

---

## 1. 상호 보완적인 두 가지 기울기 무결성 검사

스칼라 손실 단위 테스트만으로는 전치된 투영, 누락된 마스크, 스케일링 오류 같은 역전파 버그를 놓치기 쉽습니다. `synop-inspect`는 정확성 검증(`GradientChecker`)과 스펙트럼 안정성 진단(`JacobianLens`)을 분리합니다.

두 모듈 모두 외부 의존성 없이 순수 Rust `f64`와 결정론적 `PhiloxRng` 프로브로 동작합니다.

:::cards
@card [유한차분 스텐실] `Richardson4th` (`grad_checker.rs`)
보폭 $h$와 $h/2$의 중앙차분을 결합해 $O(h^2)$ 테일러 오차항을 소거합니다. 기본값은 `eps = 1e-3`으로, 부동소수점 상쇄 구간까지 $h$를 줄이지 않고도 $O(h^4)$ 절단 정밀도를 확보합니다.

@card [수반성] `check_adjoint_vjp_jvp` (`grad_checker.rs`)
Kahan 보정 내적(`kahan_dot`)과 결정론적 가우시안 프로브 `16`쌍으로 행렬-프리 항등식 $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$을 검사합니다. 프로브당 $O(1)$ 호출로 JVP/VJP 오류를 잡아냅니다.

@card [스펙트럼] `JacobianLens` (`jacobian_lens.rs`)
특잇값 $\sigma_{\max}, \sigma_{\min}$, 조건수 $\kappa$, 평균 제곱 이득 $\chi_1$, 안정 랭크, 섀넌 유효 랭크를 산출합니다. 차원에 따라 정확 순환 Jacobi SVD와 행렬-프리 무작위 부분공간 반복을 자동 전환합니다.

@card [등거리성] `DynamicalIsometryProfile` (`jacobian_lens.rs`)
계층 순서대로 $\ln \sigma_{\max}$를 누적해 전체 학습에 자원을 쓰기 전에 `worst_vanishing_layer`, `worst_exploding_layer`, `worst_rank_collapse_layer`를 식별합니다.
:::

```mermaid
flowchart TD
    subgraph GC["도함수 정확성 (grad_checker.rs)"]
        FD["FiniteDiffMethod::Richardson4th<br/>(-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)) / 6h"]:::copper
        ADJ["check_adjoint_vjp_jvp()<br/>&lt;Jv, u&gt; == &lt;v, J^T u&gt; (kahan_dot)"]:::copper
        HES["check_hessian_symmetry()<br/>&lt;u, Hv&gt; == &lt;v, Hu&gt;"]:::copper
    end

    subgraph JL["스펙트럼 건전성 (jacobian_lens.rs)"]
        DIM{"min(in_dim, out_dim) &lt;= 32?"}:::teal
        EXACT["JVP/VJP 정확 야코비안 구성<br/>그램 행렬 순환 Jacobi SVD"]:::teal
        MF["행렬-프리 무작위 추정<br/>Hutchinson Frobenius + MGS 부분공간"]:::teal
        ISO["DynamicalIsometryProfile<br/>chi_1, stable_rank, 누적 log gain"]:::teal
    end

    FD --> GC_OUT["GradCheckReport<br/>|a - n| &lt;= atol + rtol * |n|"]:::copper
    ADJ --> GC_OUT
    HES --> GC_OUT
    DIM -->|"예"| EXACT --> ISO
    DIM -->|"아니오"| MF --> ISO
```

---

## 2. 중앙 2차 차분 vs Richardson 4차 차분 유도

매끄러운 함수 $f(x)$를 테일러 전개하면 보폭 $t$에서의 대칭 중앙차분은 다음과 같습니다.

$$
D_2(t) = \frac{f(x + t) - f(x - t)}{2t} = f'(x) + \frac{f'''(x)}{6} t^2 + \frac{f^{(5)}(x)}{120} t^4 + O(t^6)
$$

$t = h$와 $t = h/2$에서 $D_2$를 평가하면 $t^2$ 오차항이 $4$배 비율로 나타납니다. Richardson 외삽법은 이를 대수적으로 소거합니다.

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

선두 절단 오차는 $-\frac{1}{480} f^{(5)}(x) h^4 = O(h^4)$까지 줄어듭니다. 총 오차는 절단 오차와 IEEE 754 `f64` 반올림 상쇄 오차($\varepsilon_{\text{mach}} / h$, $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$)의 균형으로 결정되므로, 차수가 높을수록 **더 크고 수치적으로 안정적인** 보폭 $h$를 쓸 수 있습니다.

$$
E_{\text{Central}}(h) \approx C_2 h^2 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}
$$

$$
E_{\text{Richardson}}(h) \approx C_4 h^4 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}
$$

:::compare
@col bad `Forward1st` / 좁은 보폭 `Central2nd`
- `Forward1st`는 $O(h)$ 절단 편향 때문에 아주 작은 `h`(`1e-6`)가 필요하며 상쇄 오차를 키웁니다.
- `Central2nd`는 편향을 $O(h^2)$로 줄이지만 `h`를 `1e-6` 부근으로 낮추면 뺄셈 잡음으로 `f64` 유효숫자 약 6자리를 잃습니다.
- 좌표별 전체 유한차분 계산은 $O(n)$ 순전파가 필요해 넓은 계층에서 느려집니다.

@col good `Richardson4th` + 행렬-프리 수반성 검사
- 대칭 평가 4회로 $O(h^2)$ 오차를 소거해 안전한 `default_eps = 1e-3`에서 $O(h^4)$ 정밀도를 달성합니다.
- IEEE 754 치명적 상쇄 구간과 세 자릿수 이상 거리를 유지합니다.
- `check_adjoint_vjp_jvp`(`PhiloxRng` 프로브 `16`회)와 조합해 프로브당 $O(1)$ 호출로 넓은 야코비안을 검증합니다.
:::

---

## 3. 수반성, 헤시안 대칭성, 결정론 검사

좌표별 유한차분은 작은 테스트 벡터의 정확한 기준선을 제공합니다. 고차원 계층에서는 `GradientChecker`가 야코비안을 구체화하지 않고 선형 연산자 쌍대성을 직접 검증합니다.

:::steps
#### 1. `Richardson4th`로 스칼라·벡터 기울기 검증
`GradientChecker::default()`는 `FiniteDiffMethod::Richardson4th`, `eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`를 사용합니다. 각 원소는 $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$을 만족해야 통과합니다.

#### 2. 프로브당 $O(1)$ JVP/VJP 수반성 검사
`check_adjoint_vjp_jvp`는 `PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ADJOINT_PROBE_TAG)`로 결정론적 가우시안 쌍 $(v_k, u_k)$을 생성합니다. 기본 `16`회(`adjoint_probes`)에 걸쳐 `kahan_dot(&jv, &u)`와 `kahan_dot(&v, &jtu)`를 비교합니다.

#### 3. 2계 대칭성 및 HVP 정합성 확인
`check_hessian_symmetry`는 `HESSIAN_SYM_PROBE_TAG`로 $\langle u_k, H v_k \rangle = \langle v_k, H u_k \rangle$을 검사합니다. `check_gradgrad`는 방향성 헤시안-벡터 곱을 유한차분과 대조합니다.

#### 4. 비트 단위 결정론 및 유한값 강제
`check_determinism_and_finiteness`는 기본 `4`회(`determinism_trials`) 반복 실행해 원시 `f64::to_bits`를 비교하고 비유한값과 비정규화(subnormal) 개수를 집계합니다.
:::

---

## 4. `JacobianLens` 특잇값과 초기 불안정성 조기 감지

기울기 구현이 정확해도 계층 야코비안이 신호를 깊이에 따라 지수적으로 줄이거나 키우면 학습이 실패합니다. `JacobianLens`는 각 계층 야코비안 $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$의 특잇값 스펙트럼 $\{\sigma_i\}$를 분석합니다.

`in_dim.min(out_dim) <= 32`(`EXACT_AUTO_MIN_DIM_THRESHOLD`)일 때는 `in_dim <= out_dim`이면 `exact_jacobian_from_jvp`, 그렇지 않으면 `exact_jacobian_from_vjp`로 $J$를 구성합니다. 이후 더 작은 그램 행렬($J^\top J$ 또는 $J J^\top$)에 순수 Rust 순환 Jacobi 고유값 해석기(최대 `128`회 스윕)를 적용합니다.

더 큰 계층은 행렬-프리 추정으로 전환합니다. `PhiloxRng` 라데마허 Hutchinson 프로브(`hutchinson_probes = 32`)로 $\|J\|_F^2$를 추정하고, 2패스 수정 Gram-Schmidt 부분공간 반복(`power_iters = 32`, `top_k = 8`, 오버샘플링 `2`)과 Rayleigh-Ritz로 상위 특잇값을 추출합니다.

이 지표로 학습 시작 전 세 가지 이상 징후를 감지합니다.

- **소실(Vanishing)**: $\sigma_{\max} < 10^{-3}$ 또는 평균 제곱 특이 이득 $\chi_1 = \|J\|_F^2 / \text{in\_dim} < 10^{-3}$.
- **폭발(Exploding)**: $\sigma_{\max} > 10^2$ 또는 누적 로그 이득 $\sum \ln \sigma_{\max}$의 급격한 증가.
- **랭크 붕괴(Rank collapse)**: 정규화 안정 랭크 $(\|J\|_F^2 / \sigma_{\max}^2) / \min(\text{in\_dim}, \text{out\_dim}) < 0.15$.

---

## 5. 스텐실, 임계값 및 심볼 레퍼런스

:::details `GradientChecker` 스텐실 및 `JacobianLens` 기본값
| 구성 요소 / 메서드 | 수식 또는 규칙 | 기본 파라미터 |
| :--- | :--- | :--- |
| `FiniteDiffMethod::Forward1st` | $(f(x + h e_i) - f(x)) / h$, 오차 $O(h)$ | `default_eps = 1e-6` |
| `FiniteDiffMethod::Central2nd` | $(f(x + h e_i) - f(x - h e_i)) / (2h)$, 오차 $O(h^2)$ | `default_eps = 1e-4` |
| `FiniteDiffMethod::Richardson4th` | $(-f(x+h) + 8f(x+h/2) - 8f(x-h/2) + f(x-h)) / (6h)$, 오차 $O(h^4)$ | `default_eps = 1e-3` (기본값) |
| 원소 허용 오차 | $\|a - n\| \le \text{atol} + \text{rtol} \cdot \|n\|$ | `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$ (`kahan_dot`) | `adjoint_probes = 16`, `seed = 0x6AAD_C4EC` |
| `check_determinism_and_finiteness` | `f64::to_bits` 비트 일치, NaN/Inf, subnormal 검사 | `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | 정확 그램 Jacobi SVD vs 행렬-프리 전환 기준 | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| 행렬-프리 부분공간 반복 | Hutchinson $\|J\|_F^2$ + 2패스 MGS + Rayleigh-Ritz | `power_iters = 32`, `top_k = 8`, `hutchinson_probes = 32` |
| `vanishing_threshold` | `sigma_max < t \|\| chi_1 < t` | `1e-3` |
| `exploding_threshold` | `sigma_max > t` | `1e2` |
| `ill_conditioned_threshold` | 조건수 $\kappa = \sigma_{\max} / \sigma_{\min}$ | `1e4` |
| `rank_collapse_ratio` | `stable_rank / min(in_dim, out_dim) < r` | `0.15` |
| 섀넌 유효 랭크 | $\exp(-\sum_i p_i \ln p_i)$, $p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | 항상 보고 |
:::
