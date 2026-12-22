# 综合诊断工具：梯度爆炸·LLM 熵值·DType/设备/OS 不兼容控制与 `JacobianLens`

:::tldr
- **解决的问题** | 深度学习与 LLM 运行崩溃的根因不仅限于反向传播公式写错，还横跨**梯度爆炸/消失**、**`NaN`/`Inf` 与溢出**、**LLM 输出熵塌缩与 logit 暴走**、**GPU 代际 DType 冲突**、**设备不支持的 ISA 指令**以及**OS 缺失系统调用或动态库**等全栈层级。
- **统一设计** | SynOP 将 `synop-inspect`（`NormChecker`、`LogitEntropyForensics`、`GradientChecker`、`JacobianLens` 及各类取证分析器）、`synop-dist`（`DTypeCompatibilityResolver`）、`synop-hal`（`GpuArchProfile`）与 `synop-pal`（OS 抽象与动态 `dlopen` 回退）整合为一套**综合错误与兼容性控制体系**。
- **运行时与语言支持** | `synop-inspect` 全局启用 `#![forbid(unsafe_code)]`，内置 Kahan 补偿内积、确定性 `PhiloxRng` 探针、`DiagnosticsSuite`（JSON/Markdown/HTML 报告），并在 **Rust · Python · TypeScript · C99/C++20 · C#/Unity · Java 23** 6 种开发语言间对等支持。
:::

---

## 1. 预备核心术语

- **梯度爆炸 / 消失（Gradient Exploding / Vanishing）**：反向传播过程中各层梯度范数（`||∇W||₂`）呈指数放大导致权重发散，或趋近于 `0` 令浅层参数停止学习。可通过相邻层梯度流动比（`layer_flow_ratio`）与累积对数增益（$\sum \ln \sigma_{\max}$）提前检出。
- **裁剪饱和（Clip Saturation）**：为抑制梯度爆炸而施加 `clip_grad_norm`，但绝大多数步骤的梯度都顶在上限上，导致方向信息被严重压平（`global_clip_saturation_rate`）。
- **峰值因子（Crest Factor，$L_\infty / \text{RMS}$）**：张量最大绝对值与均方根（RMS）之比。当个别通道出现极端离群值（outlier）时，即便均值和方差看起来正常，`FP8`（`448.0`）或 `FP16` 量化也会立即崩溃。
- **在线 Welford z-score 尖峰**：无需将完整历史写入内存，以 $O(1)$ 空间实时更新均值和方差，检测当前步骤梯度范数是否偏离常态分布 $4\sigma$ 以上的统计方法。
- **有限差分（`Richardson4th`）与伴随性（Adjointness）**：通过小步长 $h$ 扰动输入计算数值微分（`Richardson4th`：误差 $O(h^4)$），并利用对偶恒等式 $\langle Jv, u \rangle = \langle v, J^\top u \rangle$ 来校验自动微分实现本身是否存在 Bug。
- **奇异值·条件数·稳定秩（`JacobianLens`）**：根据雅可比矩阵 $J$ 的奇异值 $\{\sigma_i\}$ 计算条件数 $\kappa = \sigma_{\max}/\sigma_{\min}$、均方增益 $\chi_1 = \|J\|_F^2/\text{in\_dim}$ 与稳定秩 $\|J\|_F^2/\sigma_{\max}^2$，在训练开始前诊断表示塌缩（rank collapse）与初期发散风险。

---

## 2. 工程中反复出现的综合错误轴与 SynOP 的统一控制

实际深度学习与 LLM 系统失败或性能停滞的常见根因可归纳为以下 **9 个维度**。SynOP 为每一维配备了独立的检测器、前置守卫与安全回退机制，在任何层级都能阻断静默损坏。

| 常见重复错误轴 | 现象与风险 | SynOP 检测器 / 控制装置与默认阈值 |
| :--- | :--- | :--- |
| **`NaN` / `Inf` / 溢出** | 单步 `NaN` 感染 `AdamW` 动量与全部权重 | `DeviceNumericStatus` 4B 锁存器 + `push_non_finite_warning` / `push_overflow_warning`（`stderr`/回调） |
| **梯度爆炸 · 消失 · 尖峰** | 损失发散至 `NaN` 或浅层停止学习 | `NormChecker`：`grad_weight_ratio`（`warn=1.0`, `critical=10.0`）、`layer_flow_ratio`（`[1e-2, 1e2]`）、Welford `z_score_spike_threshold=4.0` |
| **更新过猛 / 停滞 · 裁剪饱和** | 学习率过大或过小，长期触碰裁剪上限丢失方向 | `update_weight_ratio`（`||ΔW||₂/||W||₂`，健康 `[1e-5, 1e-2]`，危险 `1e-1`）、`global_clip_saturation_rate` |
| **LLM 输出熵塌缩 · logit 暴走** | 复读/过度自信塌缩、退化为均匀分布、`exp(88.7)` `f32` 溢出、注意力汇聚（Sink） | `analyze_logit_entropy`（`LogitEntropyConfig`：`overflow_logit_threshold=80.0`, `low=0.02`, `high=0.98`, `z_loss_mean`, `perplexity`）、`analyze_attention_weights`、`analyze_moe_routing` |
| **离群值（Outlier）与低精度崩溃** | `FP8 E4M3`（`448.0`）截断、`BF16` 下溢、死亡神经元 | `crest_factor`（`warn=15.0`, `critical=50.0`）、`dead_fraction_warn=0.5`、`ActivationDistributionProbe`、`QuantSensitivityForensics` |
| **多任务冲突 · 低 SNR · 过拟合** | 不同任务梯度相互抵消、微批次噪声过大 | `GradConflictAnalyzer`、`GradScaleAndSnrAnalyzer`、`ParamMatrixSpectralAnalyzer`（Heavy-Tail / MP）、Linear CKA / Procrustes |
| **反向传播 Bug · 秩塌缩** | 转置错误、掩码遗漏、缩放系数写错、表示维度坍塌 | `GradientChecker`（`Richardson4th` $O(h^4)$、`check_adjoint_vjp_jvp`、`check_hessian_symmetry`、`f64::to_bits` 确定性）+ `JacobianLens` |
| **DType 错误 · 异构集群冲突** | Volta `BF16` 失败、`CUDA < 12.8` NVFP4 失败、`NCCL < 2.24` FP8 报错 | `DTypeCompatibilityResolver`（`RuntimeSystemProfile`、`AutoFallback`/`StrictError`、线路提升至 `BF16`、`recommend_grad_scaler`）— 详见：[硬件·CUDA·NCCL DType 兼容性守卫](hardware-dtype-compatibility-guard.html) |
| **设备·OS 不支持的指令与动态库** | 在 SM100/SM120 上执行 Hopper `wgmma`、非 x86 AVX2 JIT、缺失 `libnccl.so.2`、非 Unix `mmap` | `GpuArchProfile::supports_flash_attention_version()`、`synop-pal` 的 `DynamicLib`/`LibrarySearchPolicy`、非 Unix 文件读取回退、非 x86 安全解释器回退 — 详见：[OS PAL 与动态 `dlopen`](os-pal-and-dynamic-dlopen.html) |

> **关键联动**：
> - **LLM 熵值与 logit 监控（`ext.rs`）**：`analyze_logit_entropy()` 基于数值稳定的 log-sum-exp 同时输出逐位置香农熵（`normalized_entropy = H / ln(V)`）、困惑度（Perplexity）、Top-1/Top-2 边际、`z_loss_mean` 与 `overflow_risk_positions`（`|logit| > 80.0`），提前捕获**过度自信塌缩（`<= 0.02`）、随机退化（`>= 0.98`）与 Softmax 溢出**。
> - **设备与 OS 不支持项预拦截**：执行前先由 `GpuArchProfile` 过滤掉各 SM 代际不支持的 ISA（`wgmma` vs `tcgen05`/TMEM vs `sm_120` 块缩放），再由 `synop-pal` 与 `synop-graph`（`x86_jit.rs`）在调用 OS/CPU 不支持的 `mmap`·`dlopen`·`AVX2+FMA` 前自动绕行至安全回退路径。

---

## 3. 核心架构

:::cards
- **实时健康监控（`norm_checker.rs`, `telemetry_reports.rs`）** | `NormChecker` 持续追踪各层 `L2`/`L_inf`/`RMS`/峰值因子/死元素比例/层间流动比/裁剪饱和率/Welford 尖峰，并即时发布 `NaN`/`Overflow` 告警
- **权重·梯度·量化取证（`param_grad.rs`, `ext.rs`）** | 提供 `GradConflictAnalyzer`（多任务梯度冲突）、`GradScaleAndSnrAnalyzer`（SNR）、`ParamMatrixSpectralAnalyzer`（MP/Heavy-Tail）、`QuantSensitivityForensics` 与 `RepresentationSimilarityProbe`（Linear CKA/Procrustes）
- **自动微分完整性校验（`grad_checker.rs`）** | 支持 `Richardson4th`（$O(h^4)$ 有限差分）、基于 Kahan 内积的无矩阵 JVP/VJP 伴随性校验（`16` 组）、海森矩阵对称性校验与按位确定性校验（`4` 次）
- **雅可比谱分析与统一报告（`jacobian_lens.rs`, `diagnostics.rs`）** | 当 `min(in, out) <= 32` 时使用精确循环 Jacobi SVD，超出后自动切换至 Hutchinson + 2 遍 MGS 子空间迭代；`DiagnosticsSuite` 导出 JSON/Markdown/HTML 快照
:::

```mermaid
flowchart TD
    TRAIN["训练 / 推理请求 (模型, DType, 目标设备, OS)"]:::copper
    GATE["前置守卫: GpuArchProfile + DTypeCompatibilityResolver + synop-pal"]:::slate
    NORM["NormChecker: 爆炸/消失, 峰值因子, 死元素, Welford 尖峰"]:::copper
    LLM["LLM 熵值与路由: analyze_logit_entropy, attention_weights, moe_routing"]:::copper
    ALERT["telemetry_reports: NaN/Inf/溢出告警与 48B 遥测"]:::slate
    FOR["取证: GradConflict, SNR, Heavy-Tail, 量化敏感度, CKA"]:::teal
    GC["GradientChecker: Richardson4th O(h^4), 伴随性, 海森, 确定性"]:::teal
    JL["JacobianLens: Jacobi SVD 或 Hutchinson+MGS (chi_1, stable_rank)"]:::teal
    SUITE["DiagnosticsSuite: SeverityLevel 判定与 JSON/MD/HTML 报告"]:::copper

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

## 4. 与传统方案的差异

:::compare
- **单纯损失曲线 / 手工 `print(grad.norm())`** | 通常直到损失变成 `NaN` 才发现异常；无法区分是哪一层峰值因子突破了 `50`、是否触碰 `FP8` 上限（`448.0`）、多任务梯度是否打架，或是自动微分转置写错了。
- **SynOP `synop-inspect` 综合诊断体系** | 将实时运行监控（`NormChecker` + `NaN`/溢出告警）、统计与量化取证（`param_grad.rs` + `ext.rs`）、$O(h^4)$ 自动微分验证（`GradientChecker`）以及谱诊断（`JacobianLens`）统一汇总为一份 `DiagnosticsSuite` 报告。
:::

---

## 5. 执行流程与 6 种开发语言映射

:::steps
1. **开发或迁移完成后立即验证正确性（`GradientChecker`）**：接入新内核或新网络层后，先跑通 `Richardson4th`（`eps = 1e-3`, `rtol = 1e-4`, `atol = 1e-5`）、`check_adjoint_vjp_jvp`（`16` 组探针）与 `check_determinism_and_finiteness`（`4` 次）。
2. **训练前检查初始化健康度（`JacobianLens`）**：通过 `analyze_dynamical_isometry()` 查看各层 $\sigma_{\max}$、$\kappa$、$\chi_1$ 与稳定秩，提前发现消失（`worst_vanishing_layer`）、爆炸（`worst_exploding_layer`）与秩塌缩（`worst_rank_collapse_layer`）。
3. **每步训练实时监控（`NormChecker` + 告警）**：调用 `observe_step()` 追踪 `grad_weight_ratio`、`update_weight_ratio`、`crest_factor`、`layer_flow_ratio`、`global_clip_saturation_rate` 及在线 Welford z-score 尖峰；发生 `NaN`/溢出时立刻触发告警回调与 `stderr` 日志。
4. **深度取证与报告导出（`ext.rs` + `DiagnosticsSuite`）**：量化前先通过 `ActivationDistributionProbe` 与 `QuantSensitivityForensics` 定位离群通道，并将汇总结果导出为 `to_json()`/`to_markdown()`/`to_html()`。
5. **6 种开发语言对等调用**：`NormChecker`、`GradientChecker`、`JacobianLens`、`DiagnosticsSuite` 均经由 C99 ABI（`synop_c_inspect.h`）向 **Rust · Python（`synop.inspect`） · TypeScript（`synop-node`） · C99/C++20（`synop/inspect.hpp`） · C#/Unity（`SynOP.Inspect`） · Java 23（`rs.synop.inspect`）** 提供一致能力。
:::

---

## 6. 当前限制与注意事项

- **非光滑点的有限差分局限**：在 `ReLU`、`abs`、`max` 的拐点（$x = 0$）附近，`Richardson4th` 的四点模板可能跨越不同斜率区间，从而放大数值微分误差。
- **低精度（`FP16`/`BF16`）有限差分**：机器 epsilon 较大时相消误差占主导，因此梯度精度验证必须使用 `f64` 累加路径（`synop-inspect` 默认配置）。
- **无矩阵谱估计方差**：`min(in, out) > 32` 时采用的 Hutchinson + 2 遍 MGS 属于随机近似；若需精确追踪窄奇异值尖峰，应调高 `hutchinson_probes` 与 `power_iters`。

---

:::details 实现规范（`NormChecker` 默认阈值 · `Richardson4th` 推导 · `JacobianLens` 参数）

**1. 中心二阶 vs `Richardson4th` 外推**（合并 $t = h$ 与 $t = h/2$ 以消去 $O(h^2)$ 项）：

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

`Central2nd` 的最优步长为 $h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}$，而 `Richardson4th` 为 $h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}$，远离 IEEE 754 灾难性相消区间，可安全使用默认 `eps = 1e-3`。

**2. 核心默认阈值与常量（`norm_checker.rs` / `grad_checker.rs` / `jacobian_lens.rs`）**

| 组件 / 阈值 | 含义 | 默认值 |
| :--- | :--- | :--- |
| `update_weight_ratio` (`min`/`max`/`critical`) | 参数更新比例 `\|\|ΔW\|\|₂ / \|\|W\|\|₂` | `1e-5` / `1e-2` / `1e-1` |
| `grad_weight_ratio` (`warn`/`critical`) | 梯度-权重比例 `\|\|∇W\|\|₂ / \|\|W\|\|₂` | `1.0` / `10.0` |
| `crest_factor` (`warn`/`critical`) | 离群值峰值因子 `L_inf / RMS` | `15.0` / `50.0` |
| `layer_flow_ratio` (`min`/`max`) | 相邻层梯度范数传播比 | `1e-2` / `1e2` |
| `dead_fraction_warn` | 恰好为 `0` 的死元素比例告警阈值 | `0.5` |
| `z_score_spike_threshold` | 在线 Welford 梯度尖峰告警阈值 | `4.0` |
| `FP8_E4M3_MAX_FINITE` / `BF16_MIN_NORMAL` | 动态范围余量基准 | `448.0` / `2^-126` |
| `LogitEntropyConfig` (`overflow` / `low` / `high`) | LLM logit 暴走及香农熵塌缩/退化阈值 | `80.0` / `0.02` / `0.98` |
| `FiniteDiffMethod::Richardson4th` | 默认四点有限差分模板 | `eps = 1e-3`, `atol = 1e-5`, `rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | 基于 Kahan 内积的伴随性探针 | `adjoint_probes = 16`, `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | 精确 Jacobi SVD 与无矩阵切换阈值 | `32` (`JACOBI_MAX_SWEEPS = 128`) |
| `vanishing` / `exploding` / `ill_conditioned` / `rank_collapse` | `JacobianLens` 告警基准 | `1e-3` / `1e2` / `1e4` / `0.15` |
| `HwTelemetrySample` | 单调计时与显存水位 POD | `48B`（`align 8`，无锁环形缓冲区） |
:::
