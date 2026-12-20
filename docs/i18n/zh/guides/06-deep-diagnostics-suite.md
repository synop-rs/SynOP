# 06 — 深度诊断套件（`synop-inspect`）

:::tldr
- **目标** | 在耗费集群算力之前捕获错误的自定义反向内核、爆炸的 Jacobian、FP8/BF16 精度陷阱、CKA 漂移与量化 SQNR 损失。
- **路径** | 范数与余量扫描（`NormChecker`）-> 有限差分与伴随检验（`GradientChecker`）-> 谱等距分析（`JacobianLens`）-> CKA 与量化 SQNR（`RepresentationSimilarityProbe` / `QuantSensitivityForensics`）。
- **保证** | `#![forbid(unsafe_code)]`、零外部 Crate、`ActiveSessionRegistry` 0.0% 空闲旁路、确定性 L0 `PhiloxRng` 探针，以及 6 语言一致接口。
:::

## 1. 零开销诊断工作流

Layer 3b（`crates/synop-inspect`）严格位于 `synop-model` 之下且零 BLAS/LAPACK 依赖，可在 CUDA 内核测试、训练循环、UE5/Unity 运行时与 CI 门禁中运行同一套数学校验器。五大专职分析器汇入 `DiagnosticsSuite` 与 `InspectReport`，输出 RFC 8259 JSON、Markdown 与离线交互式 SVG HTML。

```mermaid
flowchart TD
    subgraph Entry["模型 / 自定义算子 / 训练步"]
        REG["ActiveSessionRegistry<br/>单次加载 0.0% 空闲旁路"]
    end

    subgraph Tools["5 个 Layer-3b 诊断工具"]
        NC["NormChecker<br/>多范数、FP8/BF16、Welford"]
        GC["GradientChecker<br/>1/2/4 阶 FD 与 O(1) 伴随"]
        JL["JacobianLens<br/>Jacobi SVD 与 Hutchinson/RR"]
        CKA["RepresentationSimilarityProbe<br/>线性 CKA 与 Procrustes"]
        QF["QuantSensitivityForensics<br/>N-Shadow O(1) SQNR (26 方案)"]
    end

    subgraph Reports["统一报告与导出器"]
        DS["DiagnosticsSuite / InspectReport<br/>SeverityLevel 发现与 CI 门禁"]
        OUT["JSON / Markdown / SVG HTML<br/>DiagnosticsCallback 与 Jupyter"]
    end

    REG --> NC & GC & JL & CKA & QF
    NC & GC & JL & CKA & QF --> DS --> OUT
```

:::cards
@card [EVERY STEP] NormChecker
每步每层 $O(1)$ 内存。追踪 $L_1/L_2/L_\infty/\text{RMS}$、谱范数、更新-权重比、相邻层梯度流比、FP8 E4M3 / BF16 精度余量、裁剪饱和率与 4 阶 Welford 梯度尖峰。

@card [UNIT / CI] GradientChecker
通过 `Forward1st`、`Central2nd`、`Richardson4th`、$O(1)$ 无矩阵 VJP–JVP 伴随校验、Hessian 对称性、`gradgradcheck` 与逐比特确定性校验自定义反向内核与二阶 HVP。

@card [INIT / WARMUP] JacobianLens
提取精确循环 Jacobi SVD（$\min(m,n) \le 32$）或无矩阵 Hutchinson + Rayleigh-Ritz 奇异值谱（$\sigma_{\max}, \sigma_{\min}, \kappa, \chi_1$、稳定秩/有效秩）、`DynamicalIsometryProfile` 与 `SensitivityMap`。

@card [DRIFT / ALIGN] RepresentationSimilarityProbe
跨检查点、教师/学生层或剪枝块计算 `linear_cka` 与 `orthogonal_procrustes`，检测表征坍塌与特征漂移。

@card [QUANT] QuantSensitivityForensics
跨全部 26 种 `QuantScheme`（及自定义编解码）剖析 N-Shadow $O(1)$ SQNR，生成 `QuantRecommendationReport` / `PrecisionMap` 方案及 SmoothQuant `ChannelEqualizationPlan`。
:::

## 2. 探针生命周期与验证时序

未注册 `ProbeSession` 时，`ActiveSessionRegistry` 在单次原子加载后直接短路（0.0% 开销）。激活会话后，采样点经无锁 `StepBoundaryMarker` / `ProbeSessionStream` 流入 `DiagnosticsSuite` 与 `InspectReport`。

```mermaid
sequenceDiagram
    autonumber
    participant Model as 模型 / 算子
    participant Reg as ActiveSessionRegistry
    participant Pass as 前向 / VJP
    participant Suite as DiagnosticsSuite
    participant Rep as InspectReport

    Model->>Reg: active_signature() (单次原子加载)
    Reg-->>Pass: ProbeWeavePlan (空闲时 0.0% 旁路)
    Pass->>Suite: observe_step / GradTap / ActivationStats
    Pass->>Suite: check_adjoint_vjp_jvp / analyze_dynamical_isometry
    Suite->>Rep: 聚合 DiagnosticFinding + HwTelemetrySample
    Rep-->>Model: to_json() / to_html() / Critical 时 StopTraining
```

:::steps
#### 1. 执行零开销范数与精度余量扫描
优先调用 `NormChecker::observe_step`。检查 `has_non_finite`、`grad_norm_z_score > 4.0`、`crest_factor > 50.0`、`update_to_weight_ratio` 越出 `[1e-5, 1e-2]`、`clip_saturation_rate > 0.5`、`fp8_e4m3_headroom_db < 0` 与 `bf16_min_normal_margin < 0`。

#### 2. 用有限差分梯度检验排查自定义内核
对可疑算子运行 `GradientChecker::check_scalar_grad`（`Richardson4th`、`eps=1e-3`、`rtol=1e-6`、`atol=1e-8`）与 `check_determinism`（`determinism_trials=4`，IEEE-754 `f64::to_bits`），定位符号翻转、步幅错误或非确定性 GPU `atomicAdd` 归约。

#### 3. 审计 VJP/JVP 伴随与 Jacobian 奇异值
在大型层（$10^5\text{–}10^8$ 参数）上，用 $O(1)$ `check_adjoint_vjp_jvp`（16 个 `PhiloxRng` 探针）校验 $\langle \mathrm{JVP}(v), u \rangle = \langle v, \mathrm{VJP}(u) \rangle$，对二阶算子运行 `check_hessian_symmetry` / `check_gradgrad`。在第 0 步与预热后执行 `JacobianLens::analyze_dynamical_isometry`，定位 `worst_vanishing_layer`、`worst_exploding_layer` 与 `worst_rank_collapse_layer`。

#### 4. 运行 CKA 与量化 SQNR 取证
用 `RepresentationSimilarityProbe::linear_cka` / `orthogonal_procrustes` 对比健康与退化激活。使用 `QuantSensitivityForensics::observe_n_shadow_tap` -> `recommend_precision_map` 剖析量化误差，并用 `ActivationDistributionProbe::compute_channel_equalization` 均衡离群通道。
:::

## 3. 二阶中心差分 vs 四阶 Richardson 有限差分

有限差分总误差在截断误差与浮点相消舍入误差之间权衡：$E_{\text{total}}(h) \approx C_{\text{trunc}} h^p + C_{\text{round}} \epsilon_{\text{mach}}/h$（$\epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$），对应最优步长 $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$。

:::compare
@col a 二阶中心差分 — O(h^2)
$$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$

- **开销与默认值**：$2n$ 次前向调用；默认 `eps = 1e-4`。
- **最优步长**：$h^* \approx 6 \times 10^{-6}$，精度上限 $\sim 10^{-11}$。
- **适用场景**：中小规模平滑层的标准 `gradcheck`。

@col b 四阶 Richardson 外推 — O(h^4)（默认）
$$D_R(h) = \frac{4 D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$

- **开销与默认值**：$4n$ 次前向调用；默认 `eps = 1e-3`。
- **最优步长**：$h^* \approx 7 \times 10^{-4}$，精度上限 **$\sim 10^{-13}$**（切勿使用 `h = 1e-7`，否则相消误差会损失约 7 位有效数字）。
- **适用场景**：高曲率算子（Softmax、LogSumExp、RMSNorm、RoPE、SDE 对数概率）。
:::

| 模式 | 调用次数 | 截断阶 | 默认 `eps` | 最佳适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ 次前向 | $O(h)$ | `1e-6` | 快速原型冒烟检查（$D_f(h) = (f(x+he_i)-f(x))/h$） |
| `Central2nd` | $2n$ 次前向 | $O(h^2)$ | `1e-4` | 标准中小算子 `gradcheck` |
| `Richardson4th` | $4n$ 次前向 | **$O(h^4)$** | `1e-3` | 高曲率算子（Softmax、RMSNorm、RoPE、SDE） |
| `check_adjoint_vjp_jvp` | $16$ 次 JVP + $16$ 次 VJP | 机器 $\epsilon$ | N/A | 生产大模型层（$10^5\text{–}10^8$ 参数）通过 $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ 实现 $O(1)$ 验证 |

## 4. 可运行诊断示例（全部 6 种语言）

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

## 5. 深度参考

:::details 诊断严重级别与阈值规范
#### `SeverityLevel`、导出器与 CI 门禁模式
- **严重分级**：`SeverityLevel::Info = 0`、`SeverityLevel::Warn = 1`、`SeverityLevel::Critical = 2`。
- **导出器**：`to_json()` / `export_json()`（兼容 RFC 8259；非有限浮点序列化为 `null`，同时保留精确 `nan_count`/`pos_inf_count`）、`to_markdown()` / `export_markdown()`，以及离线自包含 SVG `to_html()` / `export_html()`（Jupyter 中支持 `_repr_html_()`）。
- **CI 门禁**：若 10 步冒烟测试中出现 `summary.has_critical == true` 或 `summary.grad_check_passed_count < summary.grad_check_count`，立即判定失败。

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

#### `NormChecker` 单张量指标与步级阈值

| 指标 / 配置字段 | 公式 / 默认值 | 健康区间与告警触发 |
| :--- | :--- | :--- |
| `l1_norm`、`l2_norm`、`linf_norm`、`rms_norm` | $\sum \lvert x_i \rvert$、$\sqrt{\sum x_i^2}$、$\max \lvert x_i \rvert$、$\sqrt{\frac{1}{N}\sum x_i^2}$ | 跨宽度尺度对比 |
| `crest_factor`（`crest_factor_warn` / `_critical`） | $L_\infty / \max(\text{RMS}, \epsilon)$；`15.0` / `50.0` | `Warn > 15.0`、`Critical > 50.0`（logit/量化离群峰） |
| `zero_fraction`（`dead_fraction_warn`） | $\frac{1}{N}\sum \mathbb{1}[x_i = 0]$；`0.5` | `Warn > 50%`（死亡 ReLU / 坍塌 LoRA） |
| `subnormal_fraction`、`nan_count`、`pos_inf_count`、`neg_inf_count` | IEEE-754 `f32` 次正规数与精确非有限计数 | 任意非有限值即触发 `Critical` |
| `fp8_e4m3_headroom_db` | $20\log_{10}(448.0 / \max(L_\infty, \epsilon))$（`FP8_E4M3_MAX_FINITE = 448.0`） | 负值 = FP8 E4M3 溢出/饱和 |
| `bf16_min_normal_margin` | $\log_{10}(\min_{x_i \neq 0}\lvert x_i \rvert / 2^{-126})$（`BF16_MIN_NORMAL = f32::MIN_POSITIVE`） | 负值 = BF16 次正规下溢风险 |
| `spectral_norm` 与 `stable_rank` | $\sigma_{\max}(W)$（`spectral_power_iters = 20`）与 $\lVert W \rVert_F^2 / \sigma_{\max}^2$ | 传入 `matrix_shape = (rows, cols)` 时计算 |
| `grad_weight_ratio_warn` / `_critical` | $\lVert \nabla W \rVert_2 / \lVert W \rVert_2$；`1.0` / `10.0` | `Warn > 1.0`、`Critical > 10.0` |
| `update_weight_ratio_min` / `_max` / `_critical` | $\lVert \Delta W \rVert_2 / \lVert W \rVert_2$；`1e-5` / `1e-2` / `1e-1` | 健康区间 $10^{-4}\text{–}10^{-2}$；超出 `[1e-5, 1e-2]` 报 `Warn`，`> 1e-1` 报 `Critical` |
| `layer_flow_ratio_min` / `_max` | $\lVert \nabla_{\text{from}} \rVert_2 / \max(\lVert \nabla_{\text{to}} \rVert_2, \epsilon)$；`1e-2` / `1e2` | 超出 `[1e-2, 1e2]` 报 `Warn`；超出 `[1e-3, 1e3]` 报 `Critical` |
| `z_score_spike_threshold` / `clip_saturation_rate` | 4 阶 `OnlineWelfordState`；`4.0`（`DiagnosticsCallback` 中为 `4.5`） | `Warn > 4.0σ`；持续裁剪饱和 `> 50%` 提示学习率过高 |

#### `JacobianLens` 求解区间、指标与默认值
- **精确循环 Jacobi SVD**（$\min(m, n) \le 32$）：通过 `exact_jacobian_from_jvp`（$n$ 次调用）、`exact_jacobian_from_vjp`（$m$ 次调用）或 `exact_jacobian_from_fd` 显式构造 $J$；在 $J^\top J$ 或 $J J^\top$ 上执行最多 128 轮纯 Rust `f64` 循环 Jacobi 扫描（$O(mn)$ 内存、$O(\min(m,n)^3)$ SVD）。
- **无矩阵 Hutchinson + 子空间 Rayleigh-Ritz**（$d \ge 256$）：使用 `hutchinson_probes = 32` 个确定性 `PhiloxRng` Rademacher 探针（$\widehat{\lVert J \rVert_F^2} = \frac{1}{P}\sum_r \lVert J z_r \rVert_2^2$）配合两遍改进 Gram-Schmidt 子空间迭代（`power_iters = 32`、`top_k = 8`、过采样 `+2`），内存仅 $O((m+n)k)$。

| 字段 / 配置 | 公式 / 默认值 | 诊断含义 |
| :--- | :--- | :--- |
| `sigma_max` / `sigma_min` | $\lVert J \rVert_2$ / 最小奇异值 | 目标接近 `1.0`；`vanishing_threshold = 1e-3`、`exploding_threshold = 1e2` |
| `condition_number`（$\kappa$） | $\sigma_{\max} / \sigma_{\min}$ | `< 10` 为理想；`ill_conditioned_threshold = 1e4` |
| `mean_squared_gain_chi1`（$\chi_1$） | $\lVert J \rVert_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | 动力学等距目标：$\chi_1 \approx 1.0$ |
| `stable_rank` / `effective_rank` | $\lVert J \rVert_F^2 / \sigma_{\max}^2$ / $\exp(-\sum_i p_i \ln p_i)$ | 当 $\text{stable\_rank} / \min(m, n) < 0.15$（`rank_collapse_ratio`）时标记秩坍塌 |
| `cumulative_log_gain` / `SensitivityMap` | $\sum_{\ell} \ln \sigma_{\max}^{(\ell)}$ / 列与行 $L_2$ 范数 | 约束深度缩放（$e^{\pm 30} \approx 10^{\pm 13}$）；`top_influential_inputs` 暴露捷径特征 |
| `seed` / `eps` | `0x51A0_7AC0` / `1e-12` | 逐比特一致的 L0 `PhiloxRng` 探针序列 |

#### `GradientChecker` 通过准则与二阶检验
- **逐元素通过准则**：$\lvert a_i - n_i \rvert \le \text{atol} + \text{rtol} \cdot \lvert n_i \rvert$（默认 `rtol = 1e-4`、`atol = 1e-5`），报告 `max_abs_err`、`max_rel_err`、`mean_abs_err`、`worst_index`、`analytic_at_worst`、`numeric_at_worst` 与 `non_finite_count`。
- **二阶与确定性检验**：`check_hessian_symmetry`（$u^\top H v \stackrel{?}{=} v^\top H u$）、`check_gradgrad`（方向 HVP 对比 $\nabla f(x + tv)$ 有限差分）以及 `check_determinism`（`determinism_trials = 4`，原始 `f64::to_bits` 对比 + `subnormal_count`）。
:::

:::details 完整诊断 API 与 C99 FFI 接口
#### Rust `synop-inspect` 模块地图（`crates/synop-inspect/src/lib.rs`）

| 模块 | 公开类型与函数 |
| :--- | :--- |
| `session` | `ActiveSessionRegistry`、`ProbeSession`、`StepBoundaryMarker`（32B seqlock）、`ProbeSessionStream`、`OnlineWelfordState`、`ProbeWeavePlan`、`ActiveProbeSignature` |
| `telemetry_reports` | `HwTelemetrySample`（48B）、`TelemetryCollector`、`InspectReport`、`DiagnosticFinding`、`SeverityLevel` |
| `param_grad` | `ParamMatrixSpectralAnalyzer`（ESD/MP/Hill-$\alpha$）、`ParamDistributionAnalyzer`、`ParamSnapshotDeltaAnalyzer`、`GradTap`（32B）、`GradConflictAnalyzer`、`GradScaleAndSnrAnalyzer`、`scan_non_finite` |
| `ext` | `HessianSpectrumProbe`、`ActivationDistributionProbe`、`ChannelEqualizationPlan`、`RepresentationSimilarityProbe`（`linear_cka`、`orthogonal_procrustes`）、`QuantSensitivityForensics`（`observe_n_shadow_tap`、`recommend_precision_map`）、`analyze_attention_weights`、`analyze_moe_routing`、`analyze_spike_rates`、`AnalyzerPlugin` |
| `jacobian_lens` | `JacobianLens`、`JacobianLensConfig`、`JacobianSpectrumReport`、`DynamicalIsometryProfile`、`SensitivityMap` |
| `grad_checker` | `GradientChecker`、`GradCheckConfig`、`FiniteDiffMethod`、`GradCheckReport`、`AdjointCheckReport`、`HessianSymmetryReport`、`DeterminismCheckReport` |
| `norm_checker` | `NormChecker`、`NormCheckerConfig`、`LayerNormInput`、`TensorNormMetrics`、`NormCheckReport`、`LayerFlowRatio`、`FP8_E4M3_MAX_FINITE`、`BF16_MIN_NORMAL` |
| `diagnostics` | `DiagnosticsSuite`、`DiagnosticsSnapshot`（+ `synop_framework::DiagnosticsCallback`） |

#### 纯 ISO C99 ABI（`cpp/include/synop/synop_c_diagnostics.h`）
- **回调（3）**：`SynopDiagScalarFn`、`SynopDiagVecFn`、`SynopDiagDropFn`
- **不透明句柄（1）**：`SynopDiagnosticsSuiteHandle`
- **定长 POD 结构体（5）**：`SynopJacobianSpectrumInfo`（80B）、`SynopGradCheckInfo`（56B）、`SynopAdjointCheckInfo`（48B）、`SynopTensorNormInfo`（112B）、`SynopLayerHealthInfo`（64B）
- **差分模板常量（3）**：`SYNOP_FD_FORWARD_1ST`（`0u`）、`SYNOP_FD_CENTRAL_2ND`（`1u`）、`SYNOP_FD_RICHARDSON_4TH`（`2u`）
- **C99 函数（16）**：
  - Jacobian：`synop_diag_jacobian_exact_matrix`、`synop_diag_jacobian_matrix_free`、`synop_diag_jacobian_sensitivity`
  - 梯度：`synop_diag_grad_check_scalar`、`synop_diag_grad_check_adjoint`、`synop_diag_grad_check_hessian_symmetry`
  - 范数：`synop_diag_tensor_norms`
  - 套件生命周期与导出：`synop_diag_suite_new`、`synop_diag_suite_free`、`synop_diag_suite_observe_layer`、`synop_diag_suite_record_jacobian`、`synop_diag_suite_record_grad_check`、`synop_diag_suite_export_json`、`synop_diag_suite_export_markdown`、`synop_diag_suite_export_html`、`synop_diag_suite_has_critical`
:::

:::details 故障现象 -> 诊断工具分诊表
| 观测现象 | 优先检查的指标 / 工具 | 常见根因 | 具体修复 |
| :--- | :--- | :--- | :--- |
| 新自定义算子导致损失停滞 | `GradientChecker::check_adjoint_vjp_jvp` 与 `check_scalar_grad`（`Richardson4th`） | 自定义 VJP 中存在符号翻转、漏转置或丢失归约缩放 | 修复反向规则直至 `adjoint` 达机器 $\epsilon$ 且 `Richardson4th` `< 1e-8` |
| 深层网络仅顶层在学，浅层冻结 | `JacobianLens::analyze_dynamical_isometry`（`cumulative_log_gain`、`worst_vanishing_layer`）与 `NormChecker::flow_ratios` | 瓶颈层或残差分支 $\sigma_{\max} \ll 1$ 或 $\chi_1 \ll 1$ | 采用正交/muP 初始化、Pre-LN / RMSNorm 或 $1/\sqrt{2L}$ 残差缩放 |
| 正常训练数百步后突发 `NaN` | `NormChecker`：`grad_norm_z_score > 4.0`、`crest_factor > 50`、`fp8_e4m3_headroom_db < 0` | 注意力 logit 离群峰或 FP8 E4M3 饱和（`> 448.0`） | 启用 QK-Norm / logit soft-capping、应用 SmoothQuant（`ChannelEqualizationPlan`）、接入 `VerifiedGrads::clip_and_verify` |
| 训练剧烈震荡、权重发散 | `update_to_weight_ratio > 1e-2`（`> 1e-1` 为 Critical）且 `clip_saturation_rate > 0.5` | 学习率过高或 AdamW 预热过短 | 将峰值学习率降至 1/2–1/3、延长预热，确认 `update_to_weight_ratio` 落回 $10^{-4}\text{–}10^{-2}$ |
| BF16 / 混合精度下静默掉点 | `bf16_min_normal_margin < 0` 或 `subnormal_fraction` 攀升 | 微小梯度下溢为 BF16 次正规数或零 | 启用 `GradScaler` 动态损失缩放，或将对数概率/累加归约保持在 `f32` |
| 表征或 LoRA 坍塌 | `stable_rank` / `effective_rank -> 1.0`、`zero_fraction > 0.5`、`linear_cka` 下滑 | 权重衰减过大、死亡 ReLU 单元或秩-1 梯度主导 | 将 ReLU 换为 SiLU/GELU、对 norm/bias 关闭权重衰减、排查 `GradConflictAnalyzer` |
| 同一种子跑出不同损失曲线 | `GradientChecker::check_determinism`（`bitwise_deterministic == false`） | 非确定性 GPU `atomicAdd`、未固定种子的 dropout 或竞态 | 开启确定性归约，并将 L0 `PhiloxRng` 种子贯穿所有随机算子 |
| 二阶优化器 / MAML / 元梯度发散 | `GradientChecker::check_hessian_symmetry` 与 `check_gradgrad` | 二阶 HVP 图不对称或陈旧（$u^\top H v \neq v^\top H u$） | 干净保留一阶计算图，并在训练前校验 HVP 对称误差 `< 1e-6` |
:::
