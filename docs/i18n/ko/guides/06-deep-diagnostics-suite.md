# 06 — 심층 진단 스위트 (`synop-inspect`)

:::tldr
- **목표** | 클러스터 연산을 소모하기 전에 잘못된 커스텀 역전파 커널, 폭발하는 야코비안, FP8/BF16 정밀도 함정, CKA 드리프트, 양자화 SQNR 손실을 포착합니다.
- **순서** | 노름 및 여유분 스캔(`NormChecker`) -> 유한 차분 및 수반 검증(`GradientChecker`) -> 스펙트럼 등거리성(`JacobianLens`) -> CKA 및 양자화 SQNR(`RepresentationSimilarityProbe` / `QuantSensitivityForensics`).
- **보장** | `#![forbid(unsafe_code)]`, 외부 크레이트 0개, `ActiveSessionRegistry` 기반 유휴 시 0.0% 우회, 결정론적 L0 `PhiloxRng` 프로브, 6개 언어 동등성을 제공합니다.
:::

> **먼저 알아둘 용어**: **유한 차분(Finite Difference)**은 입력을 아주 조금 바꾼 뒤 출력 변화량을 재서 역전파 기울기가 맞는지 대조하는 검사입니다. **SQNR(Signal-to-Quantization-Noise Ratio)**은 양자화 전후 신호 대 잡음비(dB)로, 높을수록 압축 손실이 작습니다. *(쉬운 개념 입문서: [종합 진단 도구: 기울기 폭발·수치 이상 감지와 JacobianLens](../concepts/diagnostics-and-safety.html) · [하드웨어·CUDA·NCCL DType 호환성 가드](../concepts/hardware-dtype-compatibility-guard.html))*

## 1. 제로 오버헤드 진단 워크플로

Layer 3b(`crates/synop-inspect`)는 BLAS/LAPACK 의존성 없이 `synop-model` 바로 아래에 위치하며 CUDA 커널 테스트, 학습 루프, UE5/Unity 런타임, CI 게이트에서 동일한 수학 검증기를 실행합니다. 5개의 전문 분석기가 `DiagnosticsSuite`와 `InspectReport`에 결과를 공급해 RFC 8259 JSON, Markdown, 오프라인 대화형 SVG HTML을 출력합니다.

```mermaid
flowchart TD
    subgraph Entry["모델 / 커스텀 연산 / 학습 스텝"]
        REG["ActiveSessionRegistry<br/>원자 로드 1회 · 유휴 0.0% 우회"]
    end

    subgraph Tools["Layer-3b 5종 진단 도구"]
        NC["NormChecker<br/>다중 노름, FP8/BF16, Welford"]
        GC["GradientChecker<br/>FD 1/2/4차 &amp; O(1) 수반 검증"]
        JL["JacobianLens<br/>Jacobi SVD &amp; Hutchinson/RR"]
        CKA["RepresentationSimilarityProbe<br/>선형 CKA &amp; Procrustes"]
        QF["QuantSensitivityForensics<br/>N-Shadow O(1) SQNR (26종)"]
    end

    subgraph Reports["통합 리포트 및 내보내기"]
        DS["DiagnosticsSuite / InspectReport<br/>SeverityLevel 판정 &amp; CI 게이트"]
        OUT["JSON / Markdown / SVG HTML<br/>DiagnosticsCallback &amp; Jupyter"]
    end

    REG --> NC & GC & JL & CKA & QF
    NC & GC & JL & CKA & QF --> DS --> OUT
```

:::cards
@card [EVERY STEP] NormChecker
매 스텝 레이어당 $O(1)$ 메모리로 동작합니다. $L_1/L_2/L_\infty/\text{RMS}$, 스펙트럼 노름, 갱신-가중치 비율, 인접 레이어 흐름, FP8 E4M3 / BF16 여유분, 클립 포화율, 4차 Welford 그래디언트 스파이크를 추적합니다.

@card [UNIT / CI] GradientChecker
`Forward1st`, `Central2nd`, `Richardson4th`, $O(1)$ 행렬 비생성 VJP–JVP 수반 테스트, 헤시안 대칭성, `gradgradcheck`, 비트 단위 결정론으로 커스텀 역전파 커널과 이중 역전파 HVP를 검증합니다.

@card [INIT / WARMUP] JacobianLens
정확한 순환 Jacobi SVD($\min(m,n) \le 32$) 또는 행렬 비생성 Hutchinson + Rayleigh-Ritz 스펙트럼($\sigma_{\max}, \sigma_{\min}, \kappa, \chi_1$, 안정/유효 랭크), `DynamicalIsometryProfile`, `SensitivityMap`을 추출합니다.

@card [DRIFT / ALIGN] RepresentationSimilarityProbe
체크포인트, 교사/학생 레이어, 가지치기 블록 간 `linear_cka`와 `orthogonal_procrustes`를 계산해 표현 붕괴와 피처 드리프트를 탐지합니다.

@card [QUANT] QuantSensitivityForensics
26종 `QuantScheme`(및 커스텀 코덱) 전반의 N-Shadow $O(1)$ SQNR을 프로파일링하고 `QuantRecommendationReport` / `PrecisionMap` 계획과 SmoothQuant `ChannelEqualizationPlan`을 출력합니다.
:::

## 2. 훅 라이프사이클 및 검증 순서

등록된 `ProbeSession`이 없으면 `ActiveSessionRegistry`가 단일 원자 로드로 즉시 단락됩니다(0.0% 오버헤드). 활성 세션은 락프리 `StepBoundaryMarker` / `ProbeSessionStream`을 통해 탭 데이터를 `DiagnosticsSuite`와 `InspectReport`로 전달합니다.

```mermaid
sequenceDiagram
    autonumber
    participant Model as 모델 / 연산
    participant Reg as ActiveSessionRegistry
    participant Pass as 순전파 / VJP
    participant Suite as DiagnosticsSuite
    participant Rep as InspectReport

    Model->>Reg: active_signature() (원자 로드 1회)
    Reg-->>Pass: ProbeWeavePlan (유휴 시 0.0% 우회)
    Pass->>Suite: observe_step / GradTap / ActivationStats
    Pass->>Suite: check_adjoint_vjp_jvp / analyze_dynamical_isometry
    Suite->>Rep: DiagnosticFinding + HwTelemetrySample 집계
    Rep-->>Model: to_json() / to_html() / Critical 시 StopTraining
```

:::steps
#### 1. 제로 오버헤드 노름 및 정밀도 여유분 검사 실행
`NormChecker::observe_step`을 먼저 호출합니다. `has_non_finite`, `grad_norm_z_score > 4.0`, `crest_factor > 50.0`, `[1e-5, 1e-2]`를 벗어난 `update_to_weight_ratio`, `clip_saturation_rate > 0.5`, `fp8_e4m3_headroom_db < 0`, `bf16_min_normal_margin < 0`을 확인합니다.

#### 2. 유한 차분 그래디언트 검증으로 커스텀 커널 확인
의심 연산을 `GradientChecker::check_scalar_grad`(`Richardson4th`, `eps=1e-3`, `rtol=1e-6`, `atol=1e-8`)와 `check_determinism`(`determinism_trials=4`, IEEE-754 `f64::to_bits`)으로 격리 검증해 부호 반전, 잘못된 스트라이드, 비결정적 GPU `atomicAdd` 축약을 포착합니다.

#### 3. VJP/JVP 수반 관계 및 야코비안 특잇값 감사
대형 레이어($10^5\text{–}10^8$ 파라미터)에서는 $O(1)$ `check_adjoint_vjp_jvp`(16개 `PhiloxRng` 프로브)로 $\langle \mathrm{JVP}(v), u \rangle = \langle v, \mathrm{VJP}(u) \rangle$를 검증하고, 2차 연산에는 `check_hessian_symmetry` / `check_gradgrad`를 실행합니다. 스텝 0과 웜업 직후 `JacobianLens::analyze_dynamical_isometry`를 실행해 `worst_vanishing_layer`, `worst_exploding_layer`, `worst_rank_collapse_layer`를 특정합니다.

#### 4. CKA 및 양자화 SQNR 포렌식 실행
`RepresentationSimilarityProbe::linear_cka` / `orthogonal_procrustes`로 정상 활성화와 저하된 활성화를 비교합니다. `QuantSensitivityForensics::observe_n_shadow_tap` -> `recommend_precision_map`으로 양자화 오차를 프로파일링하고 `ActivationDistributionProbe::compute_channel_equalization`으로 이상치 채널을 평준화합니다.
:::

## 3. 중앙 2차 vs Richardson 4차 유한 차분

전체 유한 차분 오차는 절단 오차와 부동소수점 소거 반올림 오차의 균형으로 결정됩니다: $E_{\text{total}}(h) \approx C_{\text{trunc}} h^p + C_{\text{round}} \epsilon_{\text{mach}}/h$ ($\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$). 최적 스텝 크기는 $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$입니다.

:::compare
@col a 중앙 2차 — O(h^2)
$$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$

- **비용 및 기본값**: 순전파 $2n$회; 기본 `eps = 1e-4`.
- **최적 스텝**: $h^* \approx 6 \times 10^{-6}$, 정밀도 한계 $\sim 10^{-11}$.
- **권장 용도**: 중소형 매끄러운 레이어의 표준 `gradcheck`.

@col b Richardson 4차 — O(h^4) (기본값)
$$D_R(h) = \frac{4 D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$

- **비용 및 기본값**: 순전파 $4n$회; 기본 `eps = 1e-3`.
- **최적 스텝**: $h^* \approx 7 \times 10^{-4}$, 정밀도 한계 **$\sim 10^{-13}$** (소거 오차로 약 7자리를 잃는 `h = 1e-7`은 사용 금지).
- **권장 용도**: 곡률이 큰 연산(Softmax, LogSumExp, RMSNorm, RoPE, SDE 로그확률).
:::

| 모드 | 호출 횟수 | 오차 차수 | 기본 `eps` | 최적 용도 |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | 순전파 $n + 1$회 | $O(h)$ | `1e-6` | 빠른 프로토타이핑 스모크 체크 ($D_f(h) = (f(x+he_i)-f(x))/h$) |
| `Central2nd` | 순전파 $2n$회 | $O(h^2)$ | `1e-4` | 중소형 연산 표준 `gradcheck` |
| `Richardson4th` | 순전파 $4n$회 | **$O(h^4)$** | `1e-3` | 고곡률 연산 (Softmax, RMSNorm, RoPE, SDE) |
| `check_adjoint_vjp_jvp` | JVP $16$회 + VJP $16$회 | 머신 $\epsilon$ | 해당 없음 | $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ 기반 대형 프로덕션 레이어($10^5\text{–}10^8$ 파라미터) $O(1)$ 검증 |

## 4. 실행 가능한 진단 예제 (6개 언어 전체)

:::tabs group=lang
@tab [rs] Rust
```rust
use std::sync::Arc;
use synop_framework::{DiagnosticsCallback, DiagnosticsCallbackConfig};
use synop_inspect::{
    ActiveSessionRegistry, DiagnosticsSnapshot, FiniteDiffMethod, GradCheckConfig,
    GradientChecker, JacobianLens, LayerNormInput, NormChecker, NormCheckerConfig,
};

// Zero-overhead check: 1 atomic load returns true when no ProbeSession is attached.
let registry = ActiveSessionRegistry::new();
assert!(registry.is_detached());

// 1. 4th-order Richardson gradient check + exact Jacobi SVD
let gc = GradientChecker::new(GradCheckConfig::for_method(FiniteDiffMethod::Richardson4th));
let rep = gc.check_scalar_grad(&[0.5, -1.2], &[0.75, 4.32], |x| Ok(x.iter().map(|v| v * v * v).sum()))?;
assert!(rep.passed);

let _spec = JacobianLens::analyze_exact_matrix(&[3.0, 0.0, 4.0, 0.0, 0.0, 2.0], 3, 2)?;

// 2. Step-level NormChecker + DiagnosticsSnapshot + Trainer callback hook
let mut nc = NormChecker::new(NormCheckerConfig::default())?;
let norm_rep = nc.observe_step(1, &[LayerNormInput::new(0, "fc1", &[0.1, -0.4, 1.2, 0.8])
    .with_weight_shape(2, 2).with_grads(&[0.01, -0.02, 0.03, 0.01])], Some(1.0))?;

let snap = DiagnosticsSnapshot::new(1, "demo_mlp").with_norm_report(norm_rep);
let _json = snap.to_json();
let _cb = DiagnosticsCallback::with_probe(DiagnosticsCallbackConfig::default(),
    Arc::new(move |step, _metrics| Some(DiagnosticsSnapshot::new(step as u64, "demo_mlp"))));
```

@tab [py] Python
```python
import json, math
from synop.inspect import JacobianLens, GradientChecker, NormChecker, DiagnosticsSuite

# 1. Richardson 4th-order gradient check, O(1) VJP-JVP adjoint, 2nd-order HVP & determinism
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
assert gc.check_hessian_symmetry(dim=2, hvp_fn=lambda v: [2.0 * v[0] + v[1], v[0] + 5.0 * v[1]])["passed"]
assert gc.check_gradgrad(
    x=[0.4, -0.7], v=[1.0, -0.5], analytic_hvp=[1.5, -1.5],
    grad_fn=lambda pt: [2.0 * pt[0] + pt[1], pt[0] + 5.0 * pt[1]],
)["passed"]
assert gc.check_determinism(eval_fn=lambda: [0.125, -2.5, 1.0])["bitwise_deterministic"]

# 2. Exact Jacobian SVD, dynamical isometry profile & sensitivity map
spec = JacobianLens.analyze_exact_matrix([3.0, 0.0, 4.0, 0.0, 0.0, 2.0], out_dim=3, in_dim=2)
assert math.isclose(spec["sigma_max"], 5.0, rel_tol=1e-12)

lens = JacobianLens(power_iters=40, top_k=4, hutchinson_probes=64, seed=42)
profile = lens.analyze_dynamical_isometry([
    ("embed", 4, 4, lambda v: [1.0 * x for x in v], lambda u: [1.0 * y for y in u]),
    ("bottleneck", 4, 4, lambda v: [1e-4 * x for x in v], lambda u: [1e-4 * y for y in u]),
    ("mlp_block", 4, 4, lambda v: [250.0 * x for x in v], lambda u: [250.0 * y for y in u]),
    ("lm_head", 4, 4, lambda v: [0.95 * x for x in v], lambda u: [0.95 * y for y in u]),
])
assert profile["worst_vanishing_layer"] == 1 and profile["worst_exploding_layer"] == 2
sens = JacobianLens.sensitivity_from_matrix([1.0, 0.0, 3.0, 0.0, 2.0, 4.0], out_dim=2, in_dim=3, top_k=2)

# 3. NormChecker + DiagnosticsSuite unified dashboard (renders inline in Jupyter via _repr_html_)
nc = NormChecker(z_score_spike_threshold=4.0)
t_norms = nc.compute_tensor_norms([0.1, -0.4, 1.2, 0.8], matrix_shape=(2, 2))
print("FP8 headroom (dB):", t_norms["fp8_e4m3_headroom_db"], "spectral:", t_norms["spectral_norm"])

suite = DiagnosticsSuite(model_name="demo_mlp")
suite.observe_layer(step=1, path_id=0, layer_name="fc1", weights=[0.1, -0.4, 1.2, 0.8],
                    shape=(2, 2), grads=[0.01, -0.02, 0.03, 0.01], updates=[1e-4, -2e-4, 3e-4, 1e-4])
suite.record_jacobian(path_id=0, layer_name="fc1", spectrum_dict=spec)
suite.record_grad_check(path_id=0, name="cubic_loss", report_dict=g_rep)
assert not suite.has_critical
payload = json.loads(suite.to_json())
html = suite.to_html()
```

@tab [ts] TypeScript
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

@tab [cpp] C++20
```cpp
#include "synop/diagnostics.hpp"
using namespace synop::diagnostics;

// 4th-order Richardson gradient check + matrix-free O(1) adjoint check (-fno-exceptions clean)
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

@tab [cs] C# / Unity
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

@tab [java] Java 23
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
:::

## 5. 상세 참조

:::details 진단 심각도 수준 및 임계값
#### `SeverityLevel`, 내보내기 및 CI 게이트 패턴
- **심각도 등급**: `SeverityLevel::Info = 0`, `SeverityLevel::Warn = 1`, `SeverityLevel::Critical = 2`.
- **내보내기**: `to_json()` / `export_json()`(RFC 8259 준수; 비유한 부동소수점은 `null`로 직렬화하되 정확한 `nan_count`/`pos_inf_count`는 유지), `to_markdown()` / `export_markdown()`, 오프라인 독립 SVG `to_html()` / `export_html()`(Jupyter `_repr_html_()` 지원).
- **CI 게이트**: 10스텝 스모크 테스트에서 `summary.has_critical == true`이거나 `summary.grad_check_passed_count < summary.grad_check_count`이면 빌드를 실패 처리합니다.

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
  "jacobian_layers": [], "grad_checks": [], "findings": []
}
```

#### `NormChecker` 단일 텐서 메트릭 및 스텝 임계값

| 메트릭 / 설정 필드 | 수식 / 기본값 | 정상 범위 및 심각도 기준 |
| :--- | :--- | :--- |
| `l1_norm`, `l2_norm`, `linf_norm`, `rms_norm` | $\sum \lvert x_i \rvert$, $\sqrt{\sum x_i^2}$, $\max \lvert x_i \rvert$, $\sqrt{\frac{1}{N}\sum x_i^2}$ | 레이어 너비 간 스케일 비교 |
| `crest_factor` (`crest_factor_warn` / `_critical`) | $L_\infty / \max(\text{RMS}, \epsilon)$; `15.0` / `50.0` | `Warn > 15.0`, `Critical > 50.0` (로짓/양자화 이상치) |
| `zero_fraction` (`dead_fraction_warn`) | $\frac{1}{N}\sum \mathbb{1}[x_i = 0]$; `0.5` | `Warn > 50%` (비활성 ReLU / 붕괴된 LoRA) |
| `subnormal_fraction`, `nan_count`, `pos_inf_count`, `neg_inf_count` | IEEE-754 `f32` 비정규수 및 정확한 비유한 원소 수 | 비유한 값 1건이라도 즉시 `Critical` |
| `fp8_e4m3_headroom_db` | $20\log_{10}(448.0 / \max(L_\infty, \epsilon))$ (`FP8_E4M3_MAX_FINITE = 448.0`) | 음수 = FP8 E4M3 오버플로/포화 |
| `bf16_min_normal_margin` | $\log_{10}(\min_{x_i \neq 0}\lvert x_i \rvert / 2^{-126})$ (`BF16_MIN_NORMAL = f32::MIN_POSITIVE`) | 음수 = BF16 비정규수 언더플로 위험 |
| `spectral_norm` 및 `stable_rank` | $\sigma_{\max}(W)$ (`spectral_power_iters = 20`) 및 $\lVert W \rVert_F^2 / \sigma_{\max}^2$ | `matrix_shape = (rows, cols)` 전달 시 계산 |
| `grad_weight_ratio_warn` / `_critical` | $\lVert \nabla W \rVert_2 / \lVert W \rVert_2$; `1.0` / `10.0` | `Warn > 1.0`, `Critical > 10.0` |
| `update_weight_ratio_min` / `_max` / `_critical` | $\lVert \Delta W \rVert_2 / \lVert W \rVert_2$; `1e-5` / `1e-2` / `1e-1` | 정상 구간 $10^{-4}\text{–}10^{-2}$; `[1e-5, 1e-2]` 이탈 시 `Warn`, `> 1e-1` 시 `Critical` |
| `layer_flow_ratio_min` / `_max` | $\lVert \nabla_{\text{from}} \rVert_2 / \max(\lVert \nabla_{\text{to}} \rVert_2, \epsilon)$; `1e-2` / `1e2` | `[1e-2, 1e2]` 이탈 시 `Warn`; `[1e-3, 1e3]` 이탈 시 `Critical` |
| `z_score_spike_threshold` / `clip_saturation_rate` | 4차 `OnlineWelfordState`; `4.0` (`DiagnosticsCallback`에서는 `4.5`) | `Warn > 4.0σ`; 지속 클립 포화 `> 50%`는 과도한 학습률 신호 |

#### `JacobianLens` 구간, 메트릭 및 기본값
- **정확한 순환 Jacobi SVD** ($\min(m, n) \le 32$): `exact_jacobian_from_jvp`($n$회), `exact_jacobian_from_vjp`($m$회), 또는 `exact_jacobian_from_fd`로 $J$를 구체화한 뒤 $J^\top J$ 또는 $J J^\top$에 순수 Rust `f64` 순환 Jacobi 스윕을 최대 128회 수행합니다($O(mn)$ 메모리, $O(\min(m,n)^3)$ SVD).
- **행렬 비생성 Hutchinson + 부분공간 Rayleigh-Ritz** ($d \ge 256$): `hutchinson_probes = 32`개의 결정론적 `PhiloxRng` Rademacher 프로브($\widehat{\lVert J \rVert_F^2} = \frac{1}{P}\sum_r \lVert J z_r \rVert_2^2$)와 2패스 Modified Gram-Schmidt 부분공간 반복(`power_iters = 32`, `top_k = 8`, 오버샘플링 `+2`)을 $O((m+n)k)$ 메모리로 실행합니다.

| 필드 / 설정 | 수식 / 기본값 | 해석 |
| :--- | :--- | :--- |
| `sigma_max` / `sigma_min` | $\lVert J \rVert_2$ / 최소 특잇값 | `1.0` 부근 목표; `vanishing_threshold = 1e-3`, `exploding_threshold = 1e2` |
| `condition_number` ($\kappa$) | $\sigma_{\max} / \sigma_{\min}$ | `< 10` 이상적; `ill_conditioned_threshold = 1e4` |
| `mean_squared_gain_chi1` ($\chi_1$) | $\lVert J \rVert_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | 동적 등거리성 목표: $\chi_1 \approx 1.0$ |
| `stable_rank` / `effective_rank` | $\lVert J \rVert_F^2 / \sigma_{\max}^2$ / $\exp(-\sum_i p_i \ln p_i)$ | $\text{stable\_rank} / \min(m, n) < 0.15$ (`rank_collapse_ratio`)이면 랭크 붕괴 경고 |
| `cumulative_log_gain` / `SensitivityMap` | $\sum_{\ell} \ln \sigma_{\max}^{(\ell)}$ / 열·행 $L_2$ 노름 | 깊이 스케일링 한계($e^{\pm 30} \approx 10^{\pm 13}$); `top_influential_inputs`가 지름길 피처 노출 |
| `seed` / `eps` | `0x51A0_7AC0` / `1e-12` | 비트 동일 L0 `PhiloxRng` 프로브 시퀀스 |

#### `GradientChecker` 통과 기준 및 2차 검증
- **원소별 통과 기준**: $\lvert a_i - n_i \rvert \le \text{atol} + \text{rtol} \cdot \lvert n_i \rvert$ (기본 `rtol = 1e-4`, `atol = 1e-5`). `max_abs_err`, `max_rel_err`, `mean_abs_err`, `worst_index`, `analytic_at_worst`, `numeric_at_worst`, `non_finite_count`를 보고합니다.
- **2차 미분 및 결정론**: `check_hessian_symmetry`($u^\top H v \stackrel{?}{=} v^\top H u$), `check_gradgrad`(방향 HVP vs $\nabla f(x + tv)$ 유한 차분), `check_determinism`(`determinism_trials = 4`, 원시 `f64::to_bits` 비교 + `subnormal_count`).
:::

:::details 전체 진단 API 및 C99 FFI 표면
#### Rust `synop-inspect` 모듈 맵 (`crates/synop-inspect/src/lib.rs`)

| 모듈 | 공개 타입 및 함수 |
| :--- | :--- |
| `session` | `ActiveSessionRegistry`, `ProbeSession`, `StepBoundaryMarker` (32B seqlock), `ProbeSessionStream`, `OnlineWelfordState`, `ProbeWeavePlan`, `ActiveProbeSignature` |
| `telemetry_reports` | `HwTelemetrySample` (48B), `TelemetryCollector`, `InspectReport`, `DiagnosticFinding`, `SeverityLevel` |
| `param_grad` | `ParamMatrixSpectralAnalyzer` (ESD/MP/Hill-$\alpha$), `ParamDistributionAnalyzer`, `ParamSnapshotDeltaAnalyzer`, `GradTap` (32B), `GradConflictAnalyzer`, `GradScaleAndSnrAnalyzer`, `scan_non_finite` |
| `ext` | `HessianSpectrumProbe`, `ActivationDistributionProbe`, `ChannelEqualizationPlan`, `RepresentationSimilarityProbe` (`linear_cka`, `orthogonal_procrustes`), `QuantSensitivityForensics` (`observe_n_shadow_tap`, `recommend_precision_map`), `analyze_attention_weights`, `analyze_moe_routing`, `analyze_spike_rates`, `AnalyzerPlugin` |
| `jacobian_lens` | `JacobianLens`, `JacobianLensConfig`, `JacobianSpectrumReport`, `DynamicalIsometryProfile`, `SensitivityMap` |
| `grad_checker` | `GradientChecker`, `GradCheckConfig`, `FiniteDiffMethod`, `GradCheckReport`, `AdjointCheckReport`, `HessianSymmetryReport`, `DeterminismCheckReport` |
| `norm_checker` | `NormChecker`, `NormCheckerConfig`, `LayerNormInput`, `TensorNormMetrics`, `NormCheckReport`, `LayerFlowRatio`, `FP8_E4M3_MAX_FINITE`, `BF16_MIN_NORMAL` |
| `diagnostics` | `DiagnosticsSuite`, `DiagnosticsSnapshot` (+ `synop_framework::DiagnosticsCallback`) |

#### 순수 ISO C99 ABI (`cpp/include/synop/synop_c_diagnostics.h`)
- **콜백 (3개)**: `SynopDiagScalarFn`, `SynopDiagVecFn`, `SynopDiagDropFn`
- **불투명 핸들 (1개)**: `SynopDiagnosticsSuiteHandle`
- **고정 레이아웃 POD 구조체 (5개)**: `SynopJacobianSpectrumInfo` (80B), `SynopGradCheckInfo` (56B), `SynopAdjointCheckInfo` (48B), `SynopTensorNormInfo` (112B), `SynopLayerHealthInfo` (64B)
- **스텐실 상수 (3개)**: `SYNOP_FD_FORWARD_1ST` (`0u`), `SYNOP_FD_CENTRAL_2ND` (`1u`), `SYNOP_FD_RICHARDSON_4TH` (`2u`)
- **C99 함수 (16개)**:
  - Jacobian: `synop_diag_jacobian_exact_matrix`, `synop_diag_jacobian_matrix_free`, `synop_diag_jacobian_sensitivity`
  - Gradient: `synop_diag_grad_check_scalar`, `synop_diag_grad_check_adjoint`, `synop_diag_grad_check_hessian_symmetry`
  - Norms: `synop_diag_tensor_norms`
  - Suite 생명주기 및 내보내기: `synop_diag_suite_new`, `synop_diag_suite_free`, `synop_diag_suite_observe_layer`, `synop_diag_suite_record_jacobian`, `synop_diag_suite_record_grad_check`, `synop_diag_suite_export_json`, `synop_diag_suite_export_markdown`, `synop_diag_suite_export_html`, `synop_diag_suite_has_critical`
:::

:::details 장애 증상 -> 진단 도구 분류 표
| 관측 증상 | 확인할 메트릭 / 도구 | 추정 근본 원인 | 구체적 조치 |
| :--- | :--- | :--- | :--- |
| 새 커스텀 연산에서 손실 정체 | `GradientChecker::check_adjoint_vjp_jvp` 및 `check_scalar_grad` (`Richardson4th`) | 커스텀 VJP의 부호 반전, 전치 누락, 축약 스케일 누락 | `adjoint`가 머신 $\epsilon$에서 통과하고 `Richardson4th` `< 1e-8`이 될 때까지 역전파 규칙 수정 |
| 깊은 스택의 상위 레이어만 학습되고 초기 레이어 동결 | `JacobianLens::analyze_dynamical_isometry` (`cumulative_log_gain`, `worst_vanishing_layer`) 및 `NormChecker::flow_ratios` | 병목 또는 잔차 분기의 $\sigma_{\max} \ll 1$ 또는 $\chi_1 \ll 1$ | 직교/muP 초기화, Pre-LN / RMSNorm, 또는 $1/\sqrt{2L}$ 잔차 스케일링 적용 |
| 수백 스텝 정상 진행 후 갑작스러운 `NaN` | `NormChecker`: `grad_norm_z_score > 4.0`, `crest_factor > 50`, `fp8_e4m3_headroom_db < 0` | 어텐션 로짓 이상치 또는 FP8 E4M3 포화 (`> 448.0`) | QK-Norm / 로짓 소프트캡 활성화, SmoothQuant(`ChannelEqualizationPlan`) 적용, `VerifiedGrads::clip_and_verify` 추가 |
| 학습 진동 및 가중치 급격한 이탈 | `update_to_weight_ratio > 1e-2` (`> 1e-1` Critical) 및 `clip_saturation_rate > 0.5` | 학습률 과다 또는 AdamW 웜업 부족 | 최대 학습률 1/2–1/3 축소, 웜업 연장, `update_to_weight_ratio`가 $10^{-4}\text{–}10^{-2}$에 안착하는지 확인 |
| BF16 / 혼합 정밀도에서 무음 정밀도 손실 | `bf16_min_normal_margin < 0` 또는 `subnormal_fraction` 상승 | 미세 그래디언트가 BF16 비정규수 또는 0으로 소실 | `GradScaler` 동적 손실 스케일링 활성화 또는 로그확률/누산 축약을 `f32`로 유지 |
| 표현 / LoRA 붕괴 | `stable_rank` / `effective_rank -> 1.0`; `zero_fraction > 0.5`; `linear_cka` 하락 | 과도한 가중치 감쇠, 비활성 ReLU, 랭크-1 그래디언트 지배 | ReLU를 SiLU/GELU로 교체, 노름/편향 가중치 감쇠 0 설정, `GradConflictAnalyzer` 점검 |
| 동일 시드에서 손실 곡선 불일치 | `GradientChecker::check_determinism` (`bitwise_deterministic == false`) | 비결정적 GPU `atomicAdd`, 미시드 드롭아웃, 레이스 컨디션 | 결정론적 축약 활성화 및 모든 확률 연산에 L0 `PhiloxRng` 시드 전달 |
| 2차 옵티마이저 / MAML / 메타 그래디언트 발산 | `GradientChecker::check_hessian_symmetry` 및 `check_gradgrad` | 비대칭이거나 오래된 2차 HVP 그래프 ($u^\top H v \neq v^\top H u$) | 1차 그래프를 깔끔히 유지하고 학습 전 HVP 대칭성 `< 1e-6` 검증 |
:::
