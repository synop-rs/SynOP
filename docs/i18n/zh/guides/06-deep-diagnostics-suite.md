# 06 — 深度诊断套件（`synop-inspect`）

静默的数值缺陷——写错的自定义反向规则、爆炸或消失的层雅可比矩阵、梯度尖峰、FP8 E4M3 饱和、BF16 非规格化下溢，或是非确定性的原子归约——往往在损失曲线肉眼可见地崩溃之前，就已经浪费了数天的集群算力。

**SynOP 深度诊断套件**（`crates/synop-inspect`，强制 `#![forbid(unsafe_code)]`，**0 个外部 crate 依赖**，采用确定性 L0 `PhiloxRng` 探针）为机器学习工程师在**全部 6 种语言**（Rust、Python、TypeScript、C99/C++20、C#/Unity IL2CPP 以及 Java 23 Panama FFM / KMP）中提供数学严谨的实时内省能力。

---

## 1. 架构总览

```mermaid
flowchart TD
    M["模型 / 自定义算子 / 训练步"] --> JL["JacobianLens<br/>精确 Jacobi SVD &amp; 无矩阵<br/>Hutchinson / Rayleigh-Ritz"]
    M --> GC["GradientChecker<br/>前向 1 阶 / 中心 2 阶 /<br/>Richardson 4 阶 / O(1) 伴随 /<br/>Hessian 对称性 / 确定性"]
    M --> NC["NormChecker<br/>L1/L2/Linf/RMS/谱范数/稳定秩<br/>FP8 &amp; BF16 裕量<br/>更新-权重比 &amp; Welford 尖峰"]

    JL & GC & NC --> DS["DiagnosticsSuite"]
    DS --> JSON["RFC 8259 JSON"]
    DS --> MD["Markdown 报告"]
    DS --> HTML["自包含交互式 SVG HTML<br/>(+ Jupyter _repr_html_())"]
    DS --> CB["DiagnosticsCallback<br/>(框架训练器钩子)"]
```

所有诊断模块严格位于 **Layer 3b**，对 `synop-model` 零向上依赖，且零外部 BLAS/LAPACK 依赖，因此你可以在自定义 CUDA 内核单元测试、PyTorch/SynOP 预训练循环、Unreal Engine C++20 运行时或 CI Pull Request 门禁中运行完全一致的数学验证器。

---

## 2. `JacobianLens` — 谱几何与动力学等距性

对于网络层 $f: \mathbb{R}^{n} \to \mathbb{R}^{m}$，局部线性映射 $J = \frac{\partial f(x)}{\partial x} \in \mathbb{R}^{m \times n}$ 同时支配着前向信号传播与反向梯度流。`JacobianLens` 自动支持两种计算机制（在 `analyze_dynamical_isometry` 中，$\min(m, n) \le 32$ 的层采用精确 SVD；更大维度的层自动无缝切换至无矩阵随机探针）：

### 精确 Jacobi SVD vs 无矩阵随机探针

| 模式 | 算法与计算开销 | 核心公式 | 适用场景 |
| :--- | :--- | :--- | :--- |
| **精确物化 + 循环 Jacobi SVD** | 通过 `exact_jacobian_from_jvp`（$n$ 次 JVP）、`exact_jacobian_from_vjp`（$m$ 次 VJP）或二阶中心有限差分（`exact_jacobian_from_fd`）物化完整 $J$。在较小维度的 Gram 矩阵（$n \le m$ 时取 $J^\top J$，否则取 $J J^\top$）上运行纯 Rust `f64` 循环 Jacobi 特征求解器（最多 128 轮扫描）。开销：$O(mn)$ 内存，$O(\min(m,n)^3)$ SVD。 | $\sigma_i = \sqrt{\lambda_i(J^\top J)}$，精确至机器精度 | 中小型算子、自定义激活函数、单元测试、$\min(m,n) \le 32$ 的层 |
| **无矩阵 Hutchinson + 子空间 Rayleigh-Ritz** | 绝不物化完整 $J$。结合 `hutchinson_probes`（默认 `32`）个确定性 `PhiloxRng` Rademacher 探针 $z_r \in \{-1, +1\}^n$，以及双遍历修正 Gram-Schmidt 子空间迭代（`power_iters=32`、`top_k=8`、过采样 `+2`）+ Rayleigh-Ritz 投影。开销：$O(P + \text{iters} \cdot (k + 2))$ 次 JVP/VJP 调用，$O((m+n)k)$ 内存。 | $\widehat{\|J\|_F^2} = \frac{1}{P}\sum_{r=1}^{P} \|J z_r\|_2^2$（对角矩阵上精确！），通过对 $J^\top J$ 的 Rayleigh-Ritz 投影求取前 $k$ 大奇异值 $\hat{\sigma}_1 \ge \dots \ge \hat{\sigma}_k$ | 高维注意力块、MLP、ResBlock、扩散 UNet（$d \ge 256$） |

### 如何解读 `JacobianSpectrumReport`、动力学等距性与灵敏度图

| 字段 / 指标 | 公式 | 健康区间与诊断含义 |
| :--- | :--- | :--- |
| `sigma_max`（$\sigma_{\max}$） | $\|J\|_2 = \max_{\|v\|_2=1} \|Jv\|_2$ | 单块理想值接近 $1.0$；`< vanishing_threshold`（`1e-3`）标记增益消失，`> exploding_threshold`（`1e2`）标记增益爆炸 |
| `sigma_min`（$\sigma_{\min}$） | $J$ 的最小奇异值 | 接近 `0` 意味着存在零空间 / 某些输入方向发生信息丢失 |
| `condition_number`（$\kappa$） | $\sigma_{\max} / \sigma_{\min}$ | `< 10` 为理想状态；`> ill_conditioned_threshold`（`1e4`）会严重拖慢一阶优化器收敛 |
| `mean_squared_gain_chi1`（$\chi_1$） | $\|J\|_F^2 / n_{\text{in}} = \frac{1}{n_{\text{in}}}\sum_i \sigma_i^2$ | **动力学等距目标**：$\chi_1 \approx 1.0$ 能在深层网络中保持激活与梯度方差稳定 |
| `stable_rank` | $\|J\|_F^2 / \sigma_{\max}^2 \in [1, \min(m, n)]$ | 数值秩的连续代理指标；发生表征坍缩时跌向 `1.0`（`rank_collapse_ratio = 0.15`） |
| `effective_rank` | $\exp\!\big(-\sum_i p_i \ln p_i\big)$，$p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | 奇异值平方谱的香农熵，刻画模型容量的均匀利用程度 |
| `cumulative_log_gain` | $\sum_{\ell=0}^{L} \ln \sigma_{\max}^{(\ell)}$ | 位于 `DynamicalIsometryProfile` 中：等距堆叠应贴近 `0`；可精准定位 `worst_vanishing_layer`、`worst_exploding_layer` 与 `worst_rank_collapse_layer` |
| `SensitivityMap` | 列范数 $\|J_{\cdot, j}\|_2$、行范数 $\|J_{i, \cdot}\|_2$ | `sensitivity_from_matrix` 按 `top_influential_inputs` 排序，揭示捷径特征或死亡输出通道 |

### `JacobianLensConfig` 默认值与实践指南

| 参数 | 默认值 | 作用 |
| :--- | :--- | :--- |
| `power_iters` | `32` | 在 $J^\top J$ 上的子空间迭代轮数（当头部奇异值紧密聚集时可提高至 `48–64`） |
| `top_k` | `8` | 无矩阵模式下提取的前 $k$ 大奇异值个数（内部自动额外过采样 `+2`） |
| `hutchinson_probes` | `32` | 估计 $\widehat{\|J\|_F^2}$ 的确定性 `PhiloxRng` Rademacher 探针数（需要更小 $\chi_1$ 方差时可提高至 `64–128`） |
| `seed` | `0x51A0_7AC0` | 可复现的 L0 Philox 种子，确保重复诊断快照逐比特一致 |
| `vanishing_threshold` | `1e-3` | 在 `DynamicalIsometryProfile` 与 `DiagnosticsSuite` 中将 $\sigma_{\max} < 10^{-3}$ 的层标记为消失 |
| `exploding_threshold` | `1e2` | 将 $\sigma_{\max} > 10^2$ 的层标记为增益爆炸 |
| `ill_conditioned_threshold` | `1e4` | 将 $\kappa = \sigma_{\max} / \sigma_{\min} > 10^4$ 的层标记为病态条件数 |
| `rank_collapse_ratio` | `0.15` | 将满足 $\text{stable\_rank} / \min(m, n) < 0.15$ 的层标记为秩坍缩 |

**深层堆叠（32–128 层 Transformer）实战经验法则：**
建议在初始化（第 0 步）与预热结束（第 500 步）时运行 `analyze_dynamical_isometry`。在动力学等距的残差网络中，每个块的 `log_sigma_max` 应紧贴 `0.0`（例如 $[-0.1, +0.15]$），使 `total_log_gain` 保持有界而不漂移至 $\pm 30$（那意味着 $e^{\pm 30} \approx 10^{\pm 13}$ 的梯度缩放！）。对小型路由/门控头调用 `sensitivity_from_matrix`，即可验证是否出现单一输入维度垄断输出方差的问题。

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

## 3. `GradientChecker` — 4 模式数值与伴随梯度校验

自定义反向内核中一个不起眼的符号反转、遗漏的链式法则因子或错误的归约步幅，都会在不触发崩溃的情况下悄悄拉低模型质量。`GradientChecker` 全面校验标量梯度（`check_scalar_grad`）、完整雅可比矩阵（`check_jacobian`）、无矩阵伴随一致性（`check_adjoint_vjp_jvp`）、二阶 HVP（`check_hessian_symmetry`、`check_gradgrad`）以及逐比特确定性（`check_determinism`）。

### 全部 4 种校验模式的完整推导与对比

1. **`Forward1st`** — $O(h)$ 截断误差（默认 `eps = 1e-6`）：
   $$D_f(h) = \frac{f(x + h e_i) - f(x)}{h} = f'(x_i) + \frac{h}{2} f''(x_i) + O(h^2)$$
   需要 $n + 1$ 次前向求值。适合快速冒烟检查，但难以将细微的 $10^{-5}$ 内核缺陷与截断误差区分开。

2. **`Central2nd`** — $O(h^2)$ 截断误差（默认 `eps = 1e-4`）：
   $$D_c(h) = \frac{f(x + h e_i) - f(x - h e_i)}{2h} = f'(x_i) + \frac{h^2}{6} f'''(x_i) + O(h^4)$$
   需要 $2n$ 次前向求值。对称扰动抵消了所有偶数阶泰勒项（$f''$、$f^{(4)}$、$\dots$）。

3. **`Richardson4th`（默认）** — $O(h^4)$ 截断误差（默认 `eps = 1e-3`）：
   对 $D_c(h)$ 与 $D_c(h/2)$ 施加一步 Richardson 外推以消除 $O(h^2)$ 项：
   $$D_R(h) = \frac{4\, D_c(h/2) - D_c(h)}{3} = \frac{-f(x + h e_i) + 8 f(x + \tfrac{h}{2} e_i) - 8 f(x - \tfrac{h}{2} e_i) + f(x - h e_i)}{6h} = f'(x_i) - \frac{h^4}{120} f^{(5)}(x_i) + O(h^6)$$
   需要 $4n$ 次求值，同时消除 $O(h^2)$ 与 $O(h^3)$ 误差！

   > **为什么在 IEEE-754 `f64` 下 `h = 1e-4 .. 1e-3` 优于 `h = 1e-7`：**
   > 总数值误差等于**截断误差**与**浮点相减抵消舍入误差**之和：
   > $$E_{\text{total}}(h) \approx C_{\text{trunc}}\, h^p + C_{\text{round}}\, \frac{\epsilon_{\text{mach}}}{h}, \qquad \epsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$$
   > 令 $E_{\text{total}}(h)$ 最小化可得 $h^* \sim \epsilon_{\text{mach}}^{1/(p+1)}$。对 `Central2nd`（$p=2$），$h^* \approx 6 \times 10^{-6}$（最高精度 $\sim 10^{-11}$）；对 `Richardson4th`（$p=4$），$h^* \approx 7 \times 10^{-4}$（最高精度可达 **$\sim 10^{-13}$**！）。若盲目选择 $h = 10^{-7}$，会在 $f(x+h) - f(x-h)$ 的灾难性相消中损失 7 位有效数字，而更小的 $h^4$ 却毫无额外收益。每当验证 Softmax、LogSumExp、RMSNorm、RoPE 或 SDE 对数概率等高曲率算子时，请优先使用 `Richardson4th` 与 `eps=1e-4..1e-3`。

4. **`O(1)` 无矩阵 VJP–JVP 伴随测试**（`check_adjoint_vjp_jvp`）：
   有限差分的前向调用次数随输入维度呈 $O(n)$ 增长，无法直接用于千万参数级的注意力或 MoE 内核。根据转置定义，对于**任意**随机输入切向量 $v \in \mathbb{R}^n$ 与输出余切向量 $u \in \mathbb{R}^m$：
   $$\langle \mathrm{JVP}(v),\; u \rangle = \langle J v,\; u \rangle \stackrel{?}{=} \langle v,\; J^\top u \rangle = \langle v,\; \mathrm{VJP}(u) \rangle$$
   仅需运行 `adjoint_probes = 16` 对确定性 `PhiloxRng` 探针，即可在 **$O(1)$ 次前向 + 反向调用**内将任意规模的自定义内核校验至浮点机器精度！

### 模式选择速查表

| 模式 | 前向/反向调用次数 | 截断误差 | 默认 `eps` | 最佳适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| `Forward1st` | $n + 1$ 次前向 | $O(h)$ | `1e-6` | 原型开发阶段的极速冒烟检查 |
| `Central2nd` | $2n$ 次前向 | $O(h^2)$ | `1e-4` | 中小型算子的标准 `gradcheck` |
| `Richardson4th` | $4n$ 次前向 | **$O(h^4)$** | `1e-3` | 高曲率算子（Softmax、RMSNorm、RoPE、SDE）的高精度验证 |
| `check_adjoint_vjp_jvp` | $16$ 次 JVP + $16$ 次 VJP | 机器精度 $\epsilon$ | 无 | 生产规模网络层（$10^5\text{–}10^8$ 参数）的 $O(1)$ 时间验证 |

### 通过/失败容差与二阶 / 确定性检查

- **逐元素通过判据**：$|a_i - n_i| \le \text{atol} + \text{rtol} \cdot |n_i|$（默认 `rtol = 1e-4`、`atol = 1e-5`），完整报告 `max_abs_err`、`max_rel_err`、`mean_abs_err`、`worst_index`、`analytic_at_worst`、`numeric_at_worst` 与 `non_finite_count`。
- **Hessian 对称性（`check_hessian_symmetry`）**：通过 HVP 闭包与 `adjoint_probes` 对随机向量校验 $u^\top (H v) \stackrel{?}{=} v^\top (H u)$，立即捕获损坏的二次反向传播 / 二阶导数规则。
- **二阶梯度校验（`check_gradgrad`）**：使用配置的差分模板（`Forward1st` / `Central2nd` / `Richardson4th`）沿方向 $v$ 对 $\nabla f(x + t v)$ 求有限差分，验证解析方向 Hessian-向量积 $H(x)v$。
- **逐比特确定性（`check_determinism`）**：调用 `eval_fn` 共 `determinism_trials = 4` 次并比对原始 IEEE-754 位模式（`f64::to_bits`），输出 `bitwise_deterministic`、`max_drift`、`non_finite_count` 与 `subnormal_count`——精准捕获非确定性 GPU `atomicAdd` 归约或未初始化缓冲区。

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

## 4. `NormChecker` — 多范数、精度裕量与 Welford 尖峰告警

`NormChecker`（`crates/synop-inspect/src/norm_checker.rs`）以每层 $O(1)$ 内存开销，在每个训练步持续检查权重、梯度、激活值与优化器更新量。

### 单张量指标（经由 `compute_tensor_norms` 返回 `TensorNormMetrics`）

| 指标 | 数学定义 | 诊断用途 |
| :--- | :--- | :--- |
| `l1_norm`、`l2_norm`、`linf_norm` | $\sum |x_i|$、$\sqrt{\sum x_i^2}$、$\max |x_i|$ | 整体能量、稀疏度与稠密幅值对比、峰值离群点 |
| `rms_norm` | $\sqrt{\frac{1}{N} \sum x_i^2}$ | 维度归一化的尺度，可在不同宽度网络层之间横向对比 |
| `crest_factor` | $L_\infty / \max(\text{RMS}, \epsilon)$ | 离群尖峰程度；`15.0` 告警、`50.0` 严重告警（预示量化失真与注意力 logit 爆炸） |
| `zero_fraction` | $\frac{1}{N} \sum \mathbb{1}[x_i = 0]$ | 死亡 ReLU / 坍缩 LoRA / 被掩蔽通道探测器（`dead_fraction_warn = 0.5`） |
| `subnormal_fraction` | IEEE-754 `f32` 非规格化数占比 | 检测精度损失及 CPU/GPU 慢路径性能陷阱 |
| `nan_count`、`pos_inf_count`、`neg_inf_count` | 精确非有限值计数（`has_non_finite`） | 立即生成 `Critical` 诊断结论而不中断摘要输出 |
| `fp8_e4m3_headroom_db` | $20 \log_{10}\!\big(\frac{448.0}{\max(L_\infty, \epsilon)}\big)$ | 距离 `FP8_E4M3_MAX_FINITE = 448.0` 的分贝裕量；**为负即表示 FP8 溢出/饱和！** |
| `bf16_min_normal_margin` | $\log_{10}\!\big(\frac{\min_{x_i \neq 0}|x_i|}{2^{-126}}\big)$ | 高出 `BF16_MIN_NORMAL = f32::MIN_POSITIVE` 的数量级；**为负即存在 BF16 下溢风险！** |
| `spectral_norm` 与 `stable_rank` | $\sigma_{\max}(W)$（20 次幂迭代）与 $\|W\|_F^2 / \sigma_{\max}^2$ | 传入 `matrix_shape = (rows, cols)` 时自动计算；追踪权重秩坍缩与 Lipschitz 常数增长 |

### 步级层间比率、梯度流与四阶在线 Welford 尖峰检测（`observe_step`）

当你向 `observe_step(step, layers, grad_clip_threshold)` 传入有序层列表（`weights` 及可选的 `grads`、`activations`、`updates`、`weight_shape`）时，套件会自动追踪五类指标：

1. **梯度-权重比**（$\|\nabla W\|_2 / \|W\|_2$）：超过 `grad_weight_ratio_warn = 1.0` 告警，超过 `grad_weight_ratio_critical = 10.0` 严重告警。
2. **更新-权重比**（$\|\Delta W\|_2 / \|W\|_2$）：经典的 Karpathy/DeepMind 稳定性指标——**健康区间通常在 $10^{-4}\text{–}10^{-2}$**。`NormCheckerConfig` 在低于 `update_weight_ratio_min = 1e-5`（层冻结/更新停滞）或高于 `update_weight_ratio_max = 1e-2` 时发出告警，超过 `update_weight_ratio_critical = 1e-1`（单步更新量盖过参数本身尺度）时触发严重告警。
3. **相邻层梯度流比**（`LayerFlowRatio`）：对相邻且梯度有限的层计算 $\|\nabla_{\text{from}}\|_2 / \max(\|\nabla_{\text{to}}\|_2, \epsilon)$，超出 `[layer_flow_ratio_min = 1e-2, layer_flow_ratio_max = 1e2]` 时告警（超出 `[1e-3, 1e3]` 时触发 `Critical`），并可结合可选 `activation_norms` 捕获前向/反向衰减。
4. **在线 Welford 尖峰检测**：按 `path_id` 维护四阶 `OnlineWelfordState`，流式追踪每层梯度 $L_2$ 范数的均值与方差。预热完成后，任何满足 $|g_t - \mu| / \sigma > \text{z\_score\_spike\_threshold}$（`NormChecker` 默认 `4.0`，`DiagnosticsCallback` 默认 `4.5`）的训练步都会发出带精确 `grad_norm_z_score` 的 `Warn` 诊断。
5. **裁剪饱和率追踪**：逐层记录 `clip_saturated`，并在跨步层面统计 `clip_saturation_rate` / `global_clip_saturation_rate()`——若持续饱和率 `> 50%`，说明你的学习率或损失缩放每一步都在与梯度裁剪器对抗。

### `NormCheckerConfig` 阈值汇总

| 配置字段 | 默认值 | 严重度触发条件 |
| :--- | :--- | :--- |
| `update_weight_ratio_min` / `_max` / `_critical` | `1e-5` / `1e-2` / `1e-1` | 超出 `[1e-5, 1e-2]` 触发 `Warn`；高于 `1e-1` 触发 `Critical` |
| `grad_weight_ratio_warn` / `_critical` | `1.0` / `10.0` | 高于 `1.0` 触发 `Warn`；高于 `10.0` 触发 `Critical` |
| `crest_factor_warn` / `_critical` | `15.0` / `50.0` | 高于 `15.0` 触发 `Warn`；高于 `50.0` 触发 `Critical` |
| `layer_flow_ratio_min` / `_max` | `1e-2` / `1e2` | 超出 `[1e-2, 1e2]` 触发 `Warn`；超出 `[1e-3, 1e3]` 触发 `Critical` |
| `dead_fraction_warn` | `0.5` | 精确零值占比超过 `50%` 时触发 `Warn` |
| `z_score_spike_threshold` | `4.0` | 逐层 Welford 梯度 $L_2$ z-score 超过 `4.0σ` 时触发 `Warn` |
| `spectral_power_iters` / `eps` | `20` / `1e-12` | 控制 2D $\sigma_{\max}$ 迭代精度与防除零安全下界 |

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

## 5. `DiagnosticsSuite` 与 `DiagnosticsCallback`

`DiagnosticsSuite` 将 `NormChecker`、`JacobianLens` 与 `GradientChecker` 的输出统一汇总为单一 `DiagnosticsSnapshot`，并内置**零外部依赖的导出器**：

- **RFC 8259 JSON（`to_json()` / `export_json()`）**：严格遵循 RFC 8259 规范——非有限浮点数（`NaN`、`±Inf`）序列化为 `null`，同时完整保留精确的 `nan_count` / `pos_inf_count` 整数字段。非常适合作为 CI 回归门禁：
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
- **GitHub 风格 Markdown（`to_markdown()` / `export_markdown()`）**：可直接粘贴至 PR 评论、实验日志或 Slack/GitHub Actions 摘要。
- **自包含交互式 SVG HTML（`to_html()` / `export_html()` + Python `_repr_html_()`）**：零外部 JS 或 CDN 链接——可在任何浏览器中离线打开，并在 Jupyter Notebook 中自动内联渲染！
- **`DiagnosticsCallback`（`synop-framework`）**：可直接挂载到任意 Layer 6 训练器（`SftTrainer`、`GrpoTrainer`、`PpoTrainer`、`DpoTrainer`、`EnvPpoTrainer` 等）。支持配置 `DiagnosticsCallbackConfig { model_name, every_n_steps, max_history, spike_z_threshold, stop_on_critical }`，或通过 `DiagnosticsCallback::with_probe(cfg, probe_fn)` 每 $N$ 步注入完整的 `JacobianLens` / `NormChecker` 快照。
- **自动化 CI 门禁模式**：在 10 步冒烟测试结束时解析 `to_json()`，若 `summary.has_critical == true` 或 `summary.grad_check_passed_count < summary.grad_check_count` 则立即阻断流水线——在启动多节点大规模训练*之前*截获损坏的自定义内核、NaN 或 FP8 溢出。

---

## 6. 全部 6 种语言的完整可运行示例

### 1. Python（`synop.inspect`）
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

### 2. Rust（`synop_inspect` + `DiagnosticsCallback`）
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

### 3. TypeScript（`@synop/core` Node-API v9）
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

### 4. C++20（`synop/diagnostics.hpp`，严格兼容 `-fno-exceptions`）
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

### 5. C# / Unity（`SynOP.Inspect`）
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

### 6. Java 23 Panama FFM（`rs.synop.diagnostics.Diagnostics`）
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

## 7. 诊断分诊速查表

每当训练停滞、发散或出现异常梯度时，可按此速查表快速定位根因：

| 观测现象 | 检查指标 / 工具 | 常见根因 | 具体修复方案 |
| :--- | :--- | :--- | :--- |
| 新写的自定义算子导致损失立刻停滞 | `GradientChecker::check_adjoint_vjp_jvp` 与 `check_scalar_grad`（`Richardson4th`） | 自定义 VJP 存在符号反转、漏掉转置或丢失归约缩放系数 | 修正反向公式直至 `adjoint` 在机器精度 $\epsilon$ 通过且 `Richardson4th` 误差 `< 1e-8` |
| 深层网络只有顶层在学，浅层完全冻结 | `JacobianLens::analyze_dynamical_isometry`（`cumulative_log_gain`、`worst_vanishing_layer`）与 `NormChecker::flow_ratios` | 瓶颈层或残差分支出现 $\sigma_{\max} \ll 1$ 或 $\chi_1 \ll 1$ | 切换为正交/muP 初始化，增加 Pre-LN / RMSNorm，或将残差分支按 $1/\sqrt{2L}$ 缩放 |
| 健康运行数百步后突然出现 `NaN` | `NormChecker`：`grad_norm_z_score > 4.0`、`crest_factor > 50`、`fp8_e4m3_headroom_db < 0` | 注意力 logit 离群尖峰或 FP8 E4M3 饱和（`> 448.0`） | 启用 QK-Norm / logit 软截断，应用 SmoothQuant 通道均衡，接入 `VerifiedGrads::clip_and_verify` |
| 训练剧烈震荡，权重剧烈漂移 | `update_to_weight_ratio > 1e-2`（或 `> 1e-1` 严重告警）且 `clip_saturation_rate > 0.5` | 学习率过高或 AdamW 预热步数过短 | 将峰值学习率降低 2–3×，延长预热，确保 `update_to_weight_ratio` 稳定落入 $10^{-4}\text{–}10^{-2}$ |
| BF16 / 混合精度下静默丢失精度 | `bf16_min_normal_margin < 0` 或 `subnormal_fraction` 持续上升 | 极小梯度或损失值冲刷至 BF16 非规格化数或零 | 启用 `GradScaler` 动态损失缩放，或将累加器与对数概率归约保持在 `f32` |
| 表征 / LoRA 坍缩（输出多样性骤降） | `stable_rank` / `effective_rank` 跌向 `1.0`；`zero_fraction > 0.5` | 权重衰减过激、ReLU 神经元死亡或秩-1 梯度主导 | 将 ReLU 换为 SiLU/GELU，降低归一化/偏置层的权重衰减，使用 `GradConflictAnalyzer` 检查多任务冲突 |
| 相同种子在不同运行中产生不同损失曲线 | `GradientChecker::check_determinism`（`bitwise_deterministic == false`） | 非确定性 GPU `atomicAdd`、未播种的 dropout 或线程竞态 | 启用确定性归约内核，并将 L0 `PhiloxRng` 种子贯穿所有随机算子 |
| 二阶优化器 / MAML / 元梯度发散 | `GradientChecker::check_hessian_symmetry` 与 `check_gradgrad` | 二阶 HVP 计算图不对称或陈旧（`u^T H v != v^T H u`） | 正确保留一阶计算图，并在训练前验证 HVP 对称性误差 `< 1e-6` |
