# Richardson 四阶差分与 `JacobianLens`

:::tldr
- **目标** | 使用 `Richardson4th` 有限差分、无矩阵 JVP/VJP 伴随检查与 `JacobianLens` 谱分析，突破二阶噪声底限来验证解析自动微分导数。
- **路径** | `GradientChecker`（`Richardson4th` `O(h^4)`、`check_adjoint_vjp_jvp`、`check_hessian_symmetry`）-> `JacobianLens`（当 `min(in, out) <= 32` 时采用精确循环 Jacobi SVD，否则使用 Hutchinson + MGS 子空间迭代）。
- **保证** | `synop-inspect` 全量 `#![forbid(unsafe_code)]`、Kahan 补偿内积、确定性 `PhiloxRng` 探针，以及对梯度消失、爆炸或秩坍缩层的早期检测。
:::

---

## 1. 两种互补的梯度完整性检查

针对标量损失值的单元测试往往会漏掉隐蔽的反向传播缺陷，例如转置错误、掩码丢失或缩放偏差。`synop-inspect` 将正确性验证（`GradientChecker`）与谱稳定性分析（`JacobianLens`）清晰分离。

两个模块均以纯 Rust `f64` 运行，使用确定性 `PhiloxRng` 探针，零外部依赖。

:::cards
@card [FD 模板] `Richardson4th`（`grad_checker.rs`）
通过组合步长 $h$ 与 $h/2$ 消除中心差分的 $O(h^2)$ 泰勒误差项。默认 `eps = 1e-3`，在无需将 $h$ 压缩至严重浮点相消区间的前提下实现 $O(h^4)$ 截断精度。

@card [伴随] `check_adjoint_vjp_jvp`（`grad_checker.rs`）
在 `16` 对确定性高斯探针上使用 Kahan 补偿点积（`kahan_dot`）验证无矩阵恒等式 $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$。每个探针仅需 $O(1)$ 次求值即可捕获 JVP/VJP 缺陷。

@card [谱分析] `JacobianLens`（`jacobian_lens.rs`）
提取奇异值 $\sigma_{\max}, \sigma_{\min}$、条件数 $\kappa$、均方增益 $\chi_1$、稳定秩（stable rank）与香农有效秩。在精确循环 Jacobi SVD 与无矩阵随机子空间迭代之间自动切换。

@card [等距性] `DynamicalIsometryProfile`（`jacobian_lens.rs`）
按有序层累加 $\ln \sigma_{\max}$，在完整训练浪费算力前标出 `worst_vanishing_layer`、`worst_exploding_layer` 与 `worst_rank_collapse_layer`。
:::

```mermaid
flowchart TD
    subgraph GC["导数正确性（grad_checker.rs）"]
        FD["FiniteDiffMethod::Richardson4th<br/>(-f(x+h)+8f(x+h/2)-8f(x-h/2)+f(x-h)) / 6h"]:::copper
        ADJ["check_adjoint_vjp_jvp()<br/>&lt;Jv, u&gt; == &lt;v, J^T u&gt; (kahan_dot)"]:::copper
        HES["check_hessian_symmetry()<br/>&lt;u, Hv&gt; == &lt;v, Hu&gt;"]:::copper
    end

    subgraph JL["谱健康度（jacobian_lens.rs）"]
        DIM{"min(in_dim, out_dim) &lt;= 32?"}:::teal
        EXACT["经由 JVP/VJP 构造精确 J<br/>Gram 矩阵循环 Jacobi SVD"]:::teal
        MF["无矩阵随机估算<br/>Hutchinson Frobenius + MGS 子空间"]:::teal
        ISO["DynamicalIsometryProfile<br/>chi_1、stable_rank、累积对数增益"]:::teal
    end

    FD --> GC_OUT["GradCheckReport<br/>|a - n| &lt;= atol + rtol * |n|"]:::copper
    ADJ --> GC_OUT
    HES --> GC_OUT
    DIM -->|"是"| EXACT --> ISO
    DIM -->|"否"| MF --> ISO
```

---

## 2. 二阶中心差分与 Richardson 四阶差分推导

对光滑函数 $f(x)$ 进行泰勒展开，可得到步长为 $t$ 的对称中心差分：

$$
D_2(t) = \frac{f(x + t) - f(x - t)}{2t} = f'(x) + \frac{f'''(x)}{6} t^2 + \frac{f^{(5)}(x)}{120} t^4 + O(t^6)
$$

在 $t = h$ 与 $t = h/2$ 处计算 $D_2$ 会以 $4\times$ 比例分离出 $t^2$ 误差项。Richardson 外推在代数上精确抵消 $O(h^2)$ 项：

$$
D_4(h) = \frac{4\,D_2(h/2) - D_2(h)}{3} = \frac{-f(x + h) + 8\,f(x + h/2) - 8\,f(x - h/2) + f(x - h)}{6h}
$$

其主截断项降至 $-\frac{1}{480} f^{(5)}(x) h^4 = O(h^4)$。由于总误差需要平衡截断误差与 IEEE 754 `f64` 舍入相消误差（$\varepsilon_{\text{mach}} / h$，其中 $\varepsilon_{\text{mach}} \approx 2.22 \times 10^{-16}$），更高阶数允许使用**更大**且数值上更平稳的步长 $h$：

$$
E_{\text{Central}}(h) \approx C_2 h^2 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/3} \approx 6 \times 10^{-6}
$$

$$
E_{\text{Richardson}}(h) \approx C_4 h^4 + \frac{\varepsilon_{\text{mach}}}{h} \;\Rightarrow\; h^* \sim \varepsilon_{\text{mach}}^{1/5} \approx 7.4 \times 10^{-4}
$$

:::compare
@col bad `Forward1st` / 极小步长 `Central2nd`
- `Forward1st` 存在 $O(h)$ 截断偏差且需要极小的 `h`（`1e-6`），放大相消误差。
- `Central2nd` 将偏差降至 $O(h^2)$，但把 `h` 缩至 `1e-6` 附近会因减法噪声损失约 6 位 `f64` 精度。
- 逐坐标计算完整有限差分需要 $O(n)$ 次前向传播，在宽层上会明显停滞。

@col good `Richardson4th` + 无矩阵伴随检查
- 仅用 4 次对称求值即可抵消 $O(h^2)$ 误差，在安全的 `default_eps = 1e-3` 下达到 $O(h^4)$ 精度。
- 距 IEEE 754 灾难性相消区间多出三个数量级的安全裕度。
- 配合 `check_adjoint_vjp_jvp`（`16` 个 `PhiloxRng` 探针），每个探针仅需 $O(1)$ 次调用即可验证全宽雅可比。
:::

---

## 3. 伴随、海森对称性与确定性检查

逐坐标有限差分适合为小型测试向量建立精确基准。对于高维网络层，`GradientChecker` 在不物化雅可比矩阵的前提下直接验证线性算子对偶性。

:::steps
#### 1. 用 `Richardson4th` 验证标量/向量梯度
调用 `GradientChecker::default()`，默认使用 `FiniteDiffMethod::Richardson4th`、`eps = 1e-3`、`rtol = 1e-4` 与 `atol = 1e-5`。每个元素在满足 $|a - n| \le \text{atol} + \text{rtol} \cdot |n|$ 时通过。

#### 2. 以每探针 $O(1)$ 开销检查 JVP/VJP 伴随一致性
`check_adjoint_vjp_jvp` 从 `PhiloxRng::from_seed(seed, RngDomain::TELEMETRY).fork(ADJOINT_PROBE_TAG)` 采样确定性高斯对 $(v_k, u_k)$。在 `adjoint_probes`（默认 `16`）组探针上比较 `kahan_dot(&jv, &u)` 与 `kahan_dot(&v, &jtu)`。

#### 3. 确认二阶对称性与 HVP 正确性
`check_hessian_symmetry` 经由 `HESSIAN_SYM_PROBE_TAG` 验证 $\langle u_k, H v_k \rangle = \langle v_k, H u_k \rangle$。`check_gradgrad` 针对有限差分验证方向海森-向量积。

#### 4. 强制执行逐位确定性与有限性
`check_determinism_and_finiteness` 重复求值 `determinism_trials` 次（默认 `4`），逐位比较 `f64::to_bits` 表示，并统计非有限值与次正规数输出。
:::

---

## 4. `JacobianLens` 奇异值与早期不稳定性检测

即便梯度计算完全正确，如果某层的雅可比矩阵随深度指数收缩或放大信号，模型仍可能无法训练。`JacobianLens` 检查每层雅可比矩阵 $J \in \mathbb{R}^{\text{out\_dim} \times \text{in\_dim}}$ 的奇异谱 $\{\sigma_i\}$。

当 `in_dim.min(out_dim) <= 32`（`EXACT_AUTO_MIN_DIM_THRESHOLD`）时，它通过 `exact_jacobian_from_jvp`（当 `in_dim <= out_dim`）或 `exact_jacobian_from_vjp` 物化 $J$，再使用纯 Rust 循环 Jacobi 特征值求解器（最多 `128` 轮扫描）求解较小的 Gram 矩阵（$J^\top J$ 或 $J J^\top$）。

对于更宽的层，它自动切换为无矩阵估算：利用 `PhiloxRng` Rademacher Hutchinson 探针（`hutchinson_probes = 32`）估计 $\|J\|_F^2$，同时通过带 Rayleigh-Ritz 的两趟改进 Gram-Schmidt 子空间迭代（`power_iters = 32`、`top_k = 8`、过采样 `2`）提取主导奇异值。

基于这些指标，`JacobianLens` 会在训练开始前标出三种失效模式：

- **梯度消失（Vanishing）**：$\sigma_{\max} < 10^{-3}$ 或均方奇异增益 $\chi_1 = \|J\|_F^2 / \text{in\_dim} < 10^{-3}$。
- **梯度爆炸（Exploding）**：$\sigma_{\max} > 10^2$ 或累积对数增益 $\sum \ln \sigma_{\max}$ 快速增长。
- **秩坍缩（Rank collapse）**：归一化稳定秩 $(\|J\|_F^2 / \sigma_{\max}^2) / \min(\text{in\_dim}, \text{out\_dim}) < 0.15$。

---

## 5. 模板、阈值与符号参考

:::details `GradientChecker` 模板与 `JacobianLens` 默认值
| 组件 / 方法 | 公式或规则 | 默认参数 |
| :--- | :--- | :--- |
| `FiniteDiffMethod::Forward1st` | $(f(x + h e_i) - f(x)) / h$，误差 $O(h)$ | `default_eps = 1e-6` |
| `FiniteDiffMethod::Central2nd` | $(f(x + h e_i) - f(x - h e_i)) / (2h)$，误差 $O(h^2)$ | `default_eps = 1e-4` |
| `FiniteDiffMethod::Richardson4th` | $(-f(x+h) + 8f(x+h/2) - 8f(x-h/2) + f(x-h)) / (6h)$，误差 $O(h^4)$ | `default_eps = 1e-3`（默认） |
| 元素容差 | $\|a - n\| \le \text{atol} + \text{rtol} \cdot \|n\|$ | `atol = 1e-5`、`rtol = 1e-4` |
| `check_adjoint_vjp_jvp` | $\langle J v_k, u_k \rangle = \langle v_k, J^\top u_k \rangle$（`kahan_dot`） | `adjoint_probes = 16`、`seed = 0x6AAD_C4EC` |
| `check_determinism_and_finiteness` | 精确 `f64::to_bits`、NaN/Inf、次正规数检查 | `determinism_trials = 4` |
| `EXACT_AUTO_MIN_DIM_THRESHOLD` | 精确 Gram Jacobi SVD 与无矩阵路径切换阈值 | `32`（`JACOBI_MAX_SWEEPS = 128`） |
| 无矩阵子空间迭代 | Hutchinson $\|J\|_F^2$ + 两趟 MGS + Rayleigh-Ritz | `power_iters = 32`、`top_k = 8`、`hutchinson_probes = 32` |
| `vanishing_threshold` | `sigma_max < t \|\| chi_1 < t` | `1e-3` |
| `exploding_threshold` | `sigma_max > t` | `1e2` |
| `ill_conditioned_threshold` | 条件数 $\kappa = \sigma_{\max} / \sigma_{\min}$ | `1e4` |
| `rank_collapse_ratio` | `stable_rank / min(in_dim, out_dim) < r` | `0.15` |
| 香农有效秩 | $\exp(-\sum_i p_i \ln p_i)$，$p_i = \sigma_i^2 / \sum_j \sigma_j^2$ | 始终报告 |
:::
