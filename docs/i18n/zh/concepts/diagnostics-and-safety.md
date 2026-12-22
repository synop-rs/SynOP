# 综合诊断套件：梯度爆炸检测、数值安全与 `JacobianLens`

:::tldr
- **目标** | 在单一 `#![forbid(unsafe_code)]` crate（`synop-inspect`）中统一检测真实训练故障：梯度爆炸/消失、`NaN`/`Inf` 传播、Welford 尖峰、裁剪饱和、死神经元、FP8/BF16 离群异常值及自动微分实现缺陷。
- **流水线** | `NormChecker` + `telemetry_reports` + 深度取证（`GradConflict`、`SNR`、`QuantSensitivityForensics`、CKA）+ `GradientChecker`（`Richardson4th` `O(h^4)`）+ `JacobianLens` -> `DiagnosticsSuite`（JSON/MD/HTML）。
- **保证** | Kahan 补偿内积、确定性 `PhiloxRng` 探针以及 6 种编程语言的完整对等支持。
:::

---

## 架构总览

```mermaid
flowchart TD
    TRAIN["训练 / 评估步骤"]:::copper
    NORM["NormChecker：梯度流比率、波峰因子、Welford 尖峰"]:::copper
    ALERT["telemetry_reports：NaN/Inf/溢出告警与 48B POD"]:::slate
    FOR["深度取证：GradConflict、SNR、MP、量化敏感度、CKA"]:::teal
    GC["GradientChecker：Richardson4th O(h^4) 与伴随检查"]:::teal
    JL["JacobianLens：Jacobi SVD / Hutchinson + MGS"]:::teal
    SUITE["DiagnosticsSuite：JSON / Markdown / HTML 报告"]:::copper

    TRAIN --> NORM --> ALERT --> SUITE
    TRAIN --> FOR --> SUITE
    TRAIN --> GC --> SUITE
    TRAIN --> JL --> SUITE
    NORM --> SUITE
```
