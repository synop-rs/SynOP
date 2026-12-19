# 02 — 安全性与数值完整性架构

深度学习框架在生产环境中常面临静默缺陷：OOM 或零尺寸内存分配导致的空设备指针、因果注意力掩码或混合精度反向传播中悄然扩散的 `NaN`/`Inf`，以及全局可变 RNG 状态引发的不可复现性。

SynOP 将**消除 NULL、NaN 与 Inf 确立为类型系统的一等不变量**，而非事后补救手段。

---

## 1. 五层纵深防御模型

```mermaid
flowchart LR
    L1["1. Crate 边界<br/>#![forbid(unsafe_code)]<br/>0 生产级 .unwrap()"]
    L2["2. 物理级 NULL 排除<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. 领域标量新类型<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. 零字节类型状态<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. 零额外遍历锁存器<br/>4B DeviceNumericStatus<br/>仿射 VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

---

## 2. Crate 级 `unsafe` 隔离与零 `.unwrap()`

- **纯 Rust 核心 crate**（`synop-dtype`、`synop-opschema`、`synop-dist`、`synop-graph`、`synop-tensor`、`synop-autograd`、`synop-nn`、`synop-vision`、`synop-audio`、`synop-3d`、`synop-inspect`、`synop-model`、`synop-serve`、`synop-framework`、`synop-translate`）均在 crate 根部强制启用 `#![forbid(unsafe_code)]`。
- **`unsafe` 边界隔离**：`unsafe` 严格限定在操作系统/硬件边界模块（`synop-hal::pal`、设备驱动动态加载器以及 `synop-ffi` / `synop-node` 中的 FFI ABI 入口点），并针对明确的不变量逐一审计。
- **生产代码零 `.unwrap()`**：生产路径一律返回类型化错误（`ComputeError`、`HalError`、`InspectError`、`TranslateError` 等），绝不触发 panic。
- **禁止 NaN 不安全排序**：`clippy.toml` 禁用 `partial_cmp`，强制使用全序比较（`f32::total_cmp` / `f64::total_cmp`），确保 `NaN` 永远不会静默破坏排序、`argmax` 或 top-$k$ 路由逻辑。

---

## 3. 物理级 NULL 排除（`synop-hal`）

零字节张量与未分配缓冲区是 GPU 驱动及 C FFI 边界空指针解引用的常见根源。

SynOP 在 `synop-hal` 中从结构上拆分了底层存储表示：

- `DeviceAddr(NonZeroU64)`：已分配的设备指针在类型级别即保证非零。调用 `DeviceAddr::new(0)` 将返回 `Err(HalError::NullPointer)`。
- `DeviceBacking`：
  - `DeviceBacking::Empty` — 零尺寸视图/张量，无法作为设备地址解引用。
  - `DeviceBacking::Allocated { addr: DeviceAddr, bytes: usize, ... }` — 物理上严格非空的内存分配。
- 跨越 C99/C++20/C#/Java FFI（`synop-ffi`）时，每个不透明句柄均经过空指针检查防火墙及线程局部 `PanicFirewall`（`catch_unwind` + 错误码 + `synop_last_error_message()`），确保 Rust panic 绝不会跨越 ABI 边界展开。

---

## 4. 领域数值新类型（`synop-dtype`）

超参数、概率值、损失权重与学习率在构造时即通过零开销新类型（newtype）完成一次性校验：

| 类型 | 不变量 | 典型用途 |
| :--- | :--- | :--- |
| `FiniteF32` / `FiniteF64` | `v.is_finite()`（拒绝 `NaN`、`+Inf`、`-Inf`） | 损失值、奖励值、梯度裁剪阈值、温度参数 |
| `PositiveF32` / `PositiveF64` | `v.is_finite() && v > 0.0` | `eps`、学习率、方差下界、RoPE `theta` |
| `NonNegativeF32` | `v.is_finite() && v >= 0.0` | 权重衰减、L1/L2 范数、KL 惩罚系数 |
| `UnitIntervalF32` | `0.0 <= v <= 1.0` | Dropout 比例、EMA 衰减率、PPO 裁剪系数 $\epsilon$ |
| `LogProbF32` | `v.is_finite() && v <= 0.0` | RLVR（`GRPO`、`PPO`、`DPO`）中的 token 对数概率 |

---

## 5. 零字节幽灵类型状态：`TypedTensor<S>`（`synop-compute`）

因果注意力掩码在进入 `softmax` 之前合法地包含 $-\infty$（`-inf`）。若将所有张量一刀切地视为“有限值”，要么会禁止标准因果掩码，要么只能彻底关闭 NaN/Inf 检查。

SynOP 通过**零字节 `PhantomData` 类型状态**（`size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`）解决了这一两难问题：

- `TypedTensor<Unverified>`：新加载或从外部导入的张量；在进入安全数学流水线之前必须先通过校验。
- `TypedTensor<Finite>`：经证明不含任何 `NaN` 和 `±Inf`。
- `TypedTensor<MaskSafe>`：经证明不含 `NaN` 和 `+Inf`，仅允许为加性注意力掩码保留 `-Inf`。

### 状态转移（编译期强制检查）

```
DenseTensor / Unverified
   ├── verify_finite() ──────────▶ TypedTensor<Finite>
   └── causal_mask_f32() ────────▶ TypedTensor<MaskSafe>

TypedTensor<Finite> + TypedTensor<MaskSafe>
   └── apply_additive_mask() ────▶ TypedTensor<MaskSafe>
           └── softmax_mask_safe() ──▶ TypedTensor<Finite>   (purifies -inf -> 0.0!)
```

这一严格的类型状态不仅在 Rust（`synop_compute::TypedTensor<S>`）中生效，还完整延续到了 **C++20**（`synop::TypedTensor<synop::FiniteState>` / `MaskSafeState` / `UnverifiedState`，零运行时开销）和 **C#**（`TypedTensor<FiniteState>`）。

---

## 6. 零额外遍历数值锁存器与仿射 `VerifiedGrads<'a>`

在大型模型上单独启动内核逐一扫描梯度张量会严重浪费显存带宽。SynOP 采用两段式零额外遍历设计：

1. **4 字节无锁 `DeviceNumericStatus` 锁存器**：计算内核与反向传播算子在同一次内存写入遍历中，原子性地置位标志位（`HAS_NAN`、`HAS_INF`、`HAS_SUBNORMAL`）。
2. **仿射（Affine）`VerifiedGrads<'a>` 凭证**：
   - `verify_grads(...)` 检查锁存器或梯度缓冲区，仅当全部梯度均为有限值时，才生成一次性 `VerifiedGrads<'a>` 能力凭证。
   - `Optimizer::step_verified(&mut self, verified: VerifiedGrads<'_>)` 按值**消耗**该凭证，从而在编译期保证优化器更新步骤绝不可能将损坏的 `NaN`/`Inf` 梯度写入模型参数。

---

## 7. 确定性带密钥伪随机数生成器（`PhiloxRng`）

全局可变 RNG 状态会破坏多卡、多线程以及跨框架运行的可复现性。

- `synop-dtype::PhiloxRng` 实现了基于计数器的 **Philox-4x32-10** 算法，并提供显式域隔离（`RngDomain::WEIGHT_INIT`、`RngDomain::DROPOUT`、`RngDomain::SAMPLING`、`RngDomain::EXPLORATION`）。
- 当 `synop-translate` 导入使用了有状态 `torch.randn(...)` 的 PyTorch 模型时，`DialectVerifier`（规范模式）与 `SourceRewriter`（混合重写模式）都会自动将其提升为显式带密钥的 `PhiloxRng` / `jax.random.split` 随机流。
