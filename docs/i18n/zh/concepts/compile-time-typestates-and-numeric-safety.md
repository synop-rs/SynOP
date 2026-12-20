# 什么是编译期类型状态与数值安全？

:::tldr
- **目标** | 理解零字节 Rust 类型状态（typestate）、4 字节原子锁存器与仿射梯度令牌如何拦截静默的 `NaN`/`Inf` 污染。
- **状态** | `Unverified` -> `MaskSafe`（允许 `-Inf`）-> `Finite`（无 `NaN`、无 `±Inf`）-> `VerifiedGrads<'a>`
- **开销** | `PhantomData<M>` 运行时内存开销为 `0 B`；步边界之间仅维护单个无锁 `AtomicU32` 锁存器。
:::

---

## 1. 什么是 Rust 类型状态？

**类型状态（Typestate）** 将值的运行时不变量直接编码进其编译期类型参数。在 `synop-compute` 中，`TypedTensor<M>` 使用 `#[repr(transparent)]` 将 `DenseTensor` 与 `PhantomData<M>` 封装在一起。

编译期 `const` 断言证明所有三种状态下都有 `size_of::<TypedTensor<M>>() == size_of::<DenseTensor>()`。类型系统会在编译期拒绝非法调用，且不分配任何额外字节。

:::cards
@card [状态] `Unverified`（入口）
通过 `TypedTensor::from_raw` 包装来自 FFI、磁盘检查点或外部调用方的原始张量。在完成提升之前，无法进入仅限有限值的内核。

@card [状态] `MaskSafe`（无 `NaN` / `+Inf`）
拒绝 `NaN` 与 `+Inf`，但允许因果与填充注意力掩码使用 `-Inf`。可通过 `causal_mask_f32` 或 `verify_mask_safe` 直接构造。

@card [状态] `Finite`（严格有限）
经证明不含 `NaN`、`+Inf` 与 `-Inf`，适用于权重、激活、损失与 RL 张量。可通过 `into_mask_safe` 零成本放宽为 `MaskSafe`。

@card [锁存器] `DeviceNumericStatus`（`4 B`）
单个 `AtomicU32`，追踪 `FLAG_NAN`（第 31 位）、`FLAG_POS_INF`（第 30 位）、`FLAG_NEG_INF`（第 29 位）与首个 `op_tag`（第 0..=28 位）。避免逐内核的主机/设备同步停顿。
:::

```mermaid
stateDiagram-v2
    [*] --> Unverified: from_raw(DenseTensor)
    Unverified --> Finite: verify_finite() [拒绝 NaN, +Inf, -Inf]
    Unverified --> MaskSafe: verify_mask_safe() [拒绝 NaN, +Inf]
    Finite --> MaskSafe: into_mask_safe() [零成本放宽]
    Finite --> Finite: add_finite() [溢出检查]
    MaskSafe --> MaskSafe: apply_additive_mask() / log_softmax_mask_safe()
    MaskSafe --> Finite: softmax_mask_safe() [净化全 -Inf 行]
```

---

## 2. 为何裸 `f32` 与 `void*` 会引发静默的 ML 数值污染

在标准张量 API 中，包含 `-Inf` 的因果掩码、合法的权重张量以及被破坏的 `NaN` 梯度共享同一种运行时类型。只要漏掉一次检查，`NaN` 就会传播进优化器动量缓冲区，毁掉数小时的训练成果。

在每个算子后用阻塞式主机同步来检查所有张量会彻底摧毁吞吐量。SynOP 将编译期契约与运行时验证解耦，使检查仅发生在信任边界与步提交处。

:::compare
@col bad 裸 `f32` / 无类型张量 API
- 权重、含 `-Inf` 的掩码以及未经验证的 FFI 缓冲区共享同一类型。
- 遗漏掩码或 NaN 检查会静默失败，直到数千步后损失打印出 `nan`。
- 优化器 `step(params, grads)` 会毫无编译期阻力地接受被污染的梯度。
- 逐算子调用 `cudaDeviceSynchronize()` 检查数值会导致 GPU 流水线严重停顿。

@col good SynOP 类型状态 + `DeviceNumericStatus` + `VerifiedGrads`
- 密封的 `NumericState` 在编译期阻止 `Unverified` 张量进入 `add_finite`。
- `softmax_mask_safe` 消费 `MaskSafe`（含全 `-Inf` 行）并输出经证明的 `Finite` 概率。
- 热路径内核在不阻塞流水线的情况下将故障记录进 4 字节 `AtomicU32` 锁存器。
- `Optimizer::step_verified` 要求传入无法伪造的私有字段令牌 `VerifiedGrads<'a>`。
:::

---

## 3. 端到端数值安全流程

4 字节的 `DeviceNumericStatus` 锁存器在每个优化器步与 `VerifiedGrads<'a>` 及 `GradScaler::try_unscale_and_verify` 协同工作。由于 `VerifiedGrads<'a>` 持有 `&'a [DenseTensor]`，Rust 借用检查器会在令牌存活期间阻止修改梯度。

```mermaid
sequenceDiagram
    autonumber
    participant Kernel as 计算内核 / FFI
    participant Latch as DeviceNumericStatus（4B AtomicU32）
    participant Scaler as GradScaler / VerifiedGrads
    participant Opt as Optimizer::step_verified

    Kernel->>Latch: 遇到 NaN / +Inf / -Inf 时 record(op_tag, kind)
    Note over Kernel,Latch: 无锁 CAS 保留首个 op_tag 并按位或合并故障位
    Scaler->>Latch: check_and_clear()
    alt 锁存器已置位或发现非有限梯度
        Latch-->>Scaler: Err(NonFinite)
        Scaler-->>Opt: Ok(None) — 缩放系数回退，参数保持不变
    else 全部梯度有限且锁存器干净
        Scaler->>Scaler: 融合单趟 L2 范数 + 有限性检查（+ 可选裁剪）
        Scaler-->>Opt: Ok(VerifiedGrads&lt;'a&gt;) [私有字段]
        Opt->>Opt: 使用已验证梯度安全更新权重
    end
```

:::steps
#### 1. 将外部输入标记为 `Unverified`
使用 `TypedTensor::<Unverified>::from_raw` 包装来自 FFI、磁盘或用户缓冲区的不可信张量。直接调用 `add_finite` 或 `apply_additive_mask` 将无法通过编译。

#### 2. 在入口边界执行类型提升
对权重和激活调用 `verify_finite`，在预期包含 `-Inf` 掩码时调用 `verify_mask_safe`。任何被拒绝的值都会在 `ctx.numeric_status()` 中置位故障标记。

#### 3. 通过 `softmax_mask_safe` 净化掩码 logits
`apply_additive_mask` 输出 `TypedTensor<MaskSafe>`，`log_softmax_mask_safe` 保持 `MaskSafe`。将带掩码 logits 传入 `softmax_mask_safe` 会把全 `-Inf` 行转换为有限的 `0.0` 概率，并返回 `TypedTensor<Finite>`。

#### 4. 仅凭 `VerifiedGrads<'a>` 提交权重更新
调用 `VerifiedGrads::verify`、`VerifiedGrads::clip_and_verify` 或 `GradScaler::try_unscale_and_verify`。它们会在单次融合遍历中读取梯度完成 L2 范数与有限性检查、清除 `DeviceNumericStatus`，并将仿射令牌交给 `Optimizer::step_verified`。
:::

---

## 4. 位布局与契约参考

:::details `DeviceNumericStatus` 位布局与类型状态证明
| 符号 | 布局 / 签名 | 保证 |
| :--- | :--- | :--- |
| `TypedTensor<M>` | `#[repr(transparent)]` + `PhantomData<M>` | `0 B` 额外开销；编译期保证与 `DenseTensor` 的 `size_of` 相等。 |
| `FLAG_NAN` | 第 31 位（`1u32 << 31`） | 任一内核观测到 `NaN` 时锁存。 |
| `FLAG_POS_INF` | 第 30 位（`1u32 << 30`） | 任一内核观测到 `+Inf` 时锁存。 |
| `FLAG_NEG_INF` | 第 29 位（`1u32 << 29`） | 任一内核观测到 `-Inf` 时锁存。 |
| `OP_TAG_MASK` | 第 0..=28 位（`0x1FFF_FFFF`） | 在并发写入下保留首个非零的违规 `op_tag`。 |
| `VerifiedGrads<'a>` | `grads: &'a [DenseTensor]`、`total_norm: FiniteF32` | 私有字段禁止伪造；不可变借用阻止并发修改梯度。 |
| `GradScaler::try_unscale_and_verify` | `Result<Option<VerifiedGrads<'a>>>` | 发生溢出时回退 `scale`、递增 `skipped_steps`、清空锁存器并返回 `Ok(None)`。 |
:::
