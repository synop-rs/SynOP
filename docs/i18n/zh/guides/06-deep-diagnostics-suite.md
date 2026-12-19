# 06 — 深度诊断套件（`synop-inspect`）

静默的数值缺陷——如错误的自定义反向规则、爆炸或消失的层级雅可比矩阵、梯度尖峰、FP8 溢出或非确定性内核——往往会白白浪费数天算力。

**SynOP 深度诊断套件**（`crates/synop-inspect`，`#![forbid(unsafe_code)]`，**零外部 crate 依赖**）在全部 **6 种语言**（Rust、Python、TypeScript、C99/C++20、C#/Unity、Java 23 / KMP）中为工程师提供数学严谨的实时自省与诊断能力。

---

## 1. 架构概览

```mermaid
flowchart TD
    M["模型 / 自定义算子 / 训练步"] --> JL["JacobianLens<br/>精确 Jacobi SVD 与无矩阵<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>Forward 1st / Central 2nd /<br/>Richardson 4th / O(1) Adjoint /<br/>Hessian 对称性 / 确定性校验"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/Spectral/StableRank<br/>FP8 &amp; BF16 精度余量<br/>Update-to-Weight 与 Welford 尖峰检测"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown 报告"]
    DS --> HTML["自包含交互式 SVG HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(Framework 训练器钩子)"]
```

---

## 2. `JacobianLens` — 谱分析与动力等距性诊断

通过分析局部线性灵敏度 $J = \frac{\partial f(x)}{\partial x}$，诊断信号传播中的梯度消失/爆炸以及病态条件问题：

- **精确 Jacobi SVD**：针对中小型网络层，通过 JVP 或有限差分探测显式构建完整雅可比矩阵，计算精确奇异值 $\sigma_1 \ge \dots \ge \sigma_r$、条件数 $\kappa = \sigma_1 / \sigma_r$、Frobenius 范数、有效秩（effective rank）以及稳定秩 $\|J\|_F^2 / \|J\|_2^2$。
- **大规模无矩阵谱分析**：针对无法显式物化 $J$ 的高维网络层：
  - **Hutchinson 迹估计器**（Rademacher/高斯随机探测），用于估计 $\|J\|_F^2 = \mathrm{tr}(J^\top J)$
  - **Rayleigh-Ritz / 幂迭代（Power Iteration）**，仅依赖 JVP 与 VJP 闭包求解最大奇异值 $\sigma_{\max}$
- **多层动力等距性剖面（Dynamical Isometry Profile）**：沿网络深度追踪奇异值分布跨度，验证信号方差在深层残差/注意力堆叠中是否保持接近 $1.0$。
- **方向灵敏度图（Directional Sensitivity Map）**：定位对输出影响最大的输入坐标维度。

---

## 3. `GradientChecker` — 四模式数值与伴随梯度校验

以严格数学精度验证解析反向传播（`autograd` 或自定义内核）的正确性：

| 模式 | 公式 / 方法 | 截断误差 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **`Forward1st`** | $\frac{f(x + h e_i) - f(x)}{h}$ | $O(h)$ | 极速冒烟与基本正确性检查 |
| **`Central2nd`** | $\frac{f(x + h e_i) - f(x - h e_i)}{2h}$ | $O(h^2)$ | 标准生产级 `gradcheck` |
| **`Richardson4th`** | $\frac{4 D_c(h/2) - D_c(h)}{3}$ | **$O(h^4)$** | 对数值敏感算子（Softmax、RMSNorm、RoPE、SDE）的高精度验证 |
| **`O(1)` VJP–JVP 伴随测试** | $\langle \mathrm{JVP}(v), u \rangle \stackrel{?}{=} \langle v, \mathrm{VJP}(u) \rangle$ | 机器精度 $\epsilon$ | 仅需 $O(1)$ 次前向/反向调用即可校验**任意规模张量**（百万级以上参数）！ |

其他内置校验能力：
- **Hessian 对称性与 `gradgradcheck`（HVP）**：验证 $v^\top H w = w^\top H v$ 及二阶有限差分一致性。
- **逐比特确定性检查（Bitwise Determinism Check）**：重复执行多次求值，捕获隐藏的竞态条件或非确定性原子归约。

---

## 4. `NormChecker` — 多范数、低精度余量与尖峰检测

零外部依赖地追踪张量、权重、梯度及优化器更新的健康状态：

- **多范数指标**：$L_1$、$L_2$、$L_\infty$、RMS、非有限值计数（`NaN`/`Inf`）、零值比例、**二维谱范数 $\sigma_{\max}$** 与**稳定秩（Stable Rank）**。
- **低精度余量（Low-Precision Headroom）**：
  - `FP8 E4M3` 最大有限值饱和度比例（`FP8_E4M3_MAX_FINITE = 448.0`）
  - `BF16` 次正规数 / 下溢风险检测（`BF16_MIN_NORMAL`）
- **优化比例与层间流动**：
  - **梯度-权重比**（$\|\nabla W\|_2 / \|W\|_2$）
  - **更新-权重比**（$\|\Delta W\|_2 / \|W\|_2$，健康区间通常位于 $10^{-4} \sim 10^{-2}$）
  - **相邻层激活流比**（$\|a_{\ell+1}\|_2 / \|a_\ell\|_2$）
- **在线 Welford 尖峰告警**：利用四阶 `OnlineWelfordState` 实时维护步级范数的均值与方差，在出现突发性 z-score 尖峰时触发 `Warn` / `Critical` 诊断结论。

---

## 5. `DiagnosticsSuite` 与 `DiagnosticsCallback`

跨训练步聚合 `JacobianLens`、`GradientChecker` 与 `NormChecker` 的诊断快照，并支持多种格式导出：

- **RFC 8259 JSON**（`to_json()`）：便于接入自动化 CI 门禁与遥测管线
- **Markdown**（`to_markdown()`）：便于生成实验日志与 PR 摘要
- **自包含交互式 SVG HTML**（`to_html()`）：零外部 JS/CDN 依赖，并可通过 `_repr_html_()` 在 Jupyter 中内联渲染
- **`DiagnosticsCallback`**：可插拔的 `synop-framework` 训练器回调，在 SFT/RL/预训练运行期间自动执行每步监控。

---

## 6. Python 快速上手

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
