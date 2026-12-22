# 张量状态区分与 `NaN`/`Inf` 传播拦截

:::tldr
- **解决的问题** | 无效数值（`NaN`）或无穷大（`Inf`）扩散至权重与 `AdamW` 动量缓冲（`m`, `v`），导致整次训练报废。
- **执行路径** | 未验证输入（`Unverified`）-> 掩码安全（`MaskSafe`）/ 完全有限（`Finite`）-> 4 字节故障标志 -> 验证完成的梯度（`VerifiedGrads`）-> `step_verified`
- **运行时开销** | 状态区分本身额外内存为 `0 B`；无需每次算子都同步 GPU，仅在训练步边界检查一次。
:::

---

## 1. 需先了解的核心术语

首先明确本文涉及的数值安全术语的确切含义与成因。

- **`NaN`（Not a Number，非数值）**：如 `0 / 0`、`√(-1)`、`Inf - Inf` 等在数学上无法定义结果的浮点输出。一旦产生，与任何正常数值相加或相乘的结果都会继续保持为 `NaN`。
- **`Inf`（`+Inf` / `-Inf`，无穷大）**：超出 `f32` 可表示最大值（约 `3.4 × 10^38`）产生的上溢（`+Inf`），或如 `log(0)` 向负方向发散的结果（`-Inf`）。在注意力计算中，掩码会刻意写入 `-Inf` 以屏蔽未来 token。
- **`FFI`（Foreign Function Interface，外部函数接口）**：Python、C++、C#、Java 等其他语言直接调用 Rust 编写的 SynOP 引擎函数的边界。跨越不同语言规则时类型校验往往较为宽松，未经验证的数组或异常值容易直接流入。
- **主机-设备同步（Host-Device Synchronization）**：CPU（主机）暂停等待 GPU（设备）完成计算后再读回结果的操作。若每个算子都执行同步，GPU 流水线会反复中断，训练速度急剧下降。
- **优化器动量（`m`, `v`）**：`AdamW` 等优化器用于累积存储历史梯度均值（`m`）与平方均值（`v`）的缓冲区。一旦混入 `NaN`，后续所有训练步的权重更新都会被永久固定为 `NaN`。

---

## 2. 面临的问题与 SynOP 的解决思路

训练期间，只要反向传播或注意力计算中出现哪怕一个 `NaN` 或 `Inf`，它就会顺着流入优化器并污染 `m`、`v` 缓冲区及全部模型权重。反之，如果在每个算子上都插入主机-设备同步去检查全部元素，训练吞吐量就会崩溃。

遵循 IEEE-754（计算机实数表示与运算的国际标准）的 CPU/GPU 算术单元在物理上无法阻止 `0 / 0` 或溢出**产生** `NaN`/`Inf`。因此，SynOP 通过设置以下三道边界来切断受污染数值向权重**传播**的路径：

1. **在输入边界区分张量状态**：将来自外部、`FFI`、检查点的数据与已验证数据划分为互不兼容的类型。
2. **训练步内部仅记录 4 字节故障标志**：不在每个算子处停顿，只累积是否存在故障以及首个触发算子的标签。
3. **权重更新前执行单趟验证**：将 L2 norm（梯度整体平方和的平方根）计算与有限性检查合并为一次遍历；若失败，则不修改权重并直接取消当前步。

---

## 3. 张量的三种状态与故障标志

即便是相同的 `f32` 数组，不同用途允许出现的数值范围也不同。SynOP 使用编译期可区分的三种状态与一个 4 字节标志对其进行管理。

:::cards
@card [状态 1] `Unverified`（未验证输入）
刚从 `FFI` 边界、磁盘检查点（已保存的模型文件）或外部调用方传入的张量。在通过验证函数提升为 `Finite` 或 `MaskSafe` 之前，无法传入仅允许有限值的算子。

@card [状态 2] `MaskSafe`（禁止 `NaN`·`+Inf`，允许 `-Inf`）
如因果（causal）掩码或填充掩码等合理包含 `-Inf` 的张量。该状态阻断 `NaN` 与 `+Inf`；通过 `softmax_mask_safe` 后，即便整行全为 `-Inf`，也不会产生 `0 / 0 = NaN`，而是净化为 `0.0` 概率并以 `Finite` 返回。

@card [状态 3] `Finite`（全面禁止 `NaN`·`+Inf`·`-Inf`）
已确认所有元素均为有限数值的张量，适用于权重、激活、损失、RL 奖励等。无需额外拷贝即可传入要求 `MaskSafe` 的算子。

@card [故障标志] `DeviceNumericStatus` (`4 B`)
无需主机-设备同步即可记录故障类型（`NaN`、`+Inf`、`-Inf`）以及首个故障算子编号（`op_tag`）的 4 字节标志。在训练步边界统一读取一次并清零。
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: FFI · 检查点 · 外部输入
    Unverified --> Finite: verify_finite()（拒绝 NaN、±Inf）
    Unverified --> MaskSafe: verify_mask_safe()（拒绝 NaN、+Inf）
    Finite --> MaskSafe: into_mask_safe()（零开销）
    Finite --> Finite: add_finite()（溢出检查）
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe()（将全 -Inf 行净化为 0.0）
```

---

## 4. 与传统方案的差异

:::compare
@col bad 通用张量 API（单一 `f32` 类型）
- 权重、含 `-Inf` 的注意力掩码、刚从 `FFI` 传入的未验证缓冲都是同一类型。
- 只要漏掉一处掩码处理或 `NaN` 检查，问题往往要在数千步后才以 `loss=nan` 暴露。
- `optimizer.step(params, grads)` 会直接接收受污染梯度，永久污染 `AdamW` 的 `m`、`v`。
- 若为定位原因而开启类似 `detect_anomaly(True)` 的逐算子同步，GPU 流水线会频繁停滞。

@col good SynOP 状态区分 + 故障标志 + `VerifiedGrads`
- 将 `Unverified` 张量传入有限值专用算子的错误会在运行前被编译错误拦下。
- 包含全 `-Inf` 行的 `MaskSafe` logits 会由 `softmax_mask_safe` 净化为有限的 `0.0` 概率（`Finite`）。
- 训练步中间无需同步，仅在 4 字节标志中记录故障类别与首个原因标签。
- 未持有通过验证的 `VerifiedGrads<'a>` 时无法调用 `Optimizer::step_verified`。
:::

---

## 5. 单个训练步的实际流程

混合精度训练使用的 `GradScaler` 为防止梯度下溢（小于 `f16` 范围而被截断为 `0`），会先将损失放大 `scale` 倍执行反向传播，再在更新前缩小回 `1 / scale`。如果此过程中数值超出 `f16`/`f32` 上限成为 `Inf`，就必须降低 `scale`（回退）并跳过当前步。

在 SynOP 中，`VerifiedGrads::verify`、`clip_and_verify`、`GradScaler::try_unscale_and_verify` 会以单次遍历完成上述检查与 L2 norm 计算。一旦检测到异常，就会在修改权重（`params`）前取消整步更新。

```mermaid
sequenceDiagram
    autonumber
    participant Op as 计算内核 / FFI 边界
    participant Flag as DeviceNumericStatus (4 B)
    participant Gate as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Op->>Flag: 观测到 NaN / +Inf / -Inf 时记录故障位与首个标签
    Note over Op,Flag: 仅更新标志，不做主机-设备同步
    Gate->>Flag: check_and_clear()
    alt 标志已污染或发现非有限梯度
        Flag-->>Gate: Err(NonFinite)
        Gate-->>Opt: Ok(None) — scale 回退，权重与 (m, v) 保持不变
    else 全部梯度有限且标志正常
        Gate->>Gate: 单趟计算 L2 norm + 有限性校验（+ 可选裁剪）
        Gate-->>Opt: 签发 Ok(VerifiedGrads&lt;'a&gt;)（不可变借用防止篡改）
        Opt->>Opt: 使用已验证梯度更新权重
    end
```

:::steps
#### 1. 将外部 / `FFI` 输入包装为 `Unverified`
来自磁盘检查点或 `FFI` 的张量先以 `TypedTensor::<Unverified>::from_raw` 包装。在该状态下，`add_finite` 等有限值专用算子无法通过编译。

#### 2. 在入口边界提升为 `Finite` 或 `MaskSafe`
权重与激活使用 `verify_finite`，注意力掩码使用 `verify_mask_safe` 校验。被拒绝的值会立即在 `ctx.numeric_status()` 中置位故障标记。

#### 3. 使用 `softmax_mask_safe` 净化掩码后的 logits
叠加加法掩码后的张量维持为 `MaskSafe`。经过 `softmax_mask_safe` 后，即便整行全为 `-Inf`，也会被净化为有限的 `0.0` 概率并返回 `Finite` 张量。

#### 4. 仅在签发 `VerifiedGrads<'a>` 后更新权重
`verify`、`clip_and_verify` 或 `GradScaler::try_unscale_and_verify` 会同时确认 L2 norm 与有限性，再将令牌交给 `step_verified`。在令牌存活期间，梯度被锁定为不可修改状态。
:::

---

## 6. 当前限制与注意事项

- **不阻止 IEEE-754 算术单元内部产生异常值**：内核内部计算仍可能出现 `0 / 0` 或溢出；SynOP 拦截的是污染值**向权重与优化器状态传播的边界**。
- **保留现有 `Optimizer::step()` 兼容路径**：除 `step_verified()` 外，trait 中仍同时定义了接收未验证 `&[&DenseTensor]` 的 `step()`。
- **GPU 内核内部的 4 字节标志接入仍在进行中**：`DeviceNumericStatus` 的位布局设计为与 GPU `atomicOr` 兼容，但目前尚未覆盖所有 GPU 内核的直接写回接线。作为替代，`VerifiedGrads` 的非主机设备路径通过 `l2_norm_sq_f32`（平方和）检测 `NaN`/`Inf`（平方后 `-Inf` 会并入 `+Inf`，且报告的是张量索引而非元素索引）。
- **入口校验范围**：`verify_finite` / `verify_mask_safe` 的逐元素扫描目前面向支持 `as_host_f32()` 的主机可访问张量。
- **终端告警与事前诊断**：若希望在故障或溢出跳过时立即看到终端告警，可设置 `SYNOP_WARN_NON_FINITE=1`。若要在 `NaN` 发生前检查输出 logits 的过度尖峰或熵坍缩，可使用 `synop-inspect::analyze_logit_entropy`。

---

:::details 实现规范（Rust 类型 · 位布局 · 契约）
| 符号 | 布局 / 签名 | 保证内容 |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` (`0 B`) | 通过 `const` 断言验证 `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`。 |
| `DeviceNumericStatus` | `AtomicU32` (`4 B`) | 无锁 CAS 保留首个 `op_tag`，并按位 OR 累积故障位。 |
| `FLAG_NAN` | 第 31 位 (`1u32 << 31`) | 观测到 `NaN` 时置位。 |
| `FLAG_POS_INF` | 第 30 位 (`1u32 << 30`) | 观测到 `+Inf` 时置位。 |
| `FLAG_NEG_INF` | 第 29 位 (`1u32 << 29`) | 观测到 `-Inf` 时置位。 |
| `OP_TAG_MASK` | 第 0..=28 位 (`0x1FFF_FFFF`) | 保留首个非零故障算子标签。 |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`, `total_norm: FiniteF32` | 私有字段不可伪造；不可变借用在令牌存活期间阻止修改梯度。 |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | 检测到非有限/溢出时回退 `scale`、递增 `skipped_steps`、重置锁存并返回 `Ok(None)`。 |
| `SYNOP_WARN_NON_FINITE=1` | 环境变量 | 仅在故障/跳过分支向 `stderr` 输出 `[SYNOP CRITICAL]` / `[SYNOP WARN]`（正常步开销为 0）。 |
:::
