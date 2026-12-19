# 02 — 安全性与数值完整性架构

深度学习框架在生产环境中经常**静默失效**。与遇到缺陷时会返回 HTTP 500 的 Web 服务器不同，神经网络中的数值缺陷往往会悄无声息地输出看似合理的张量，直到运行了三天的训练任务突然崩塌为 `NaN`，或者游戏引擎中的推理工作线程在玩家设备上触发段错误（segfault）。

SynOP 将**消除 NULL、NaN、Inf 与非确定性**视为一等类型系统不变量，从 `#![no_std]` 标量叶层一路强制贯彻到 C++20、C# 与 Java 23 绑定。

---

## 1. 为什么深度学习框架会在生产环境中静默失效

在介绍 SynOP 的类型系统之前，先看五种在传统框架中每周都在上演的真实失效模式：

1. **OOM 或空视图后的 NULL / 零字节设备指针**：零长度切片（`shape = [0, 768]`）或失败的 GPU 分配返回地址 `0x0`。下游 C/CUDA 内核未经检查便直接解引用，导致驱动段错误或跨 FFI 的未定义行为。
2. **因果注意力 `-Inf` 泄漏至梯度或线性层**：上三角因果掩码在 `softmax` 之前合法地使用 `-Inf`。如果带掩码的 logit 张量意外流入投影层或残差相加——或者全填充（all-padding）行中所有位置都是 `-Inf`（`exp(-Inf) / 0.0 = 0.0 / 0.0 = NaN`）——`NaN` 就会静默污染整条反向传播路径。
3. **NaN 毒化优化器动量缓冲区**：单次 FP16 溢出就会产生一个 `NaN` 梯度。如果 `optimizer.step()` 在未验证有限性的情况下执行，AdamW 的一阶与二阶矩缓冲区（`m`、`v`）就会永久锁死在 `NaN`，即使后续 batch 完全干净，检查点也已彻底损毁。
4. **全局可变 RNG 状态漂移（`torch.manual_seed`）**：每当*任意*子系统抽取随机数时，全局 RNG 状态都会被修改。增加一个日志探针、重排异步工作线程或跨 rank 分片，都会偏移后续所有 dropout 掩码与 token 采样结果，破坏逐比特可复现性。
5. **对 NaN 静默的排序与原地别名覆盖**：标准 IEEE-754 浮点比较（`partial_cmp`）在遇到 `NaN` 时返回 `None`，静默破坏 `sort_by`、`argmax` 以及 MoE top-$k$ 专家路由。与此同时，动态图中未经检查的原地别名操作会覆写反向传播仍需读取的激活值。

---

## 2. 五层纵深防御模型

SynOP 通过五层叠加防御（外加横切全栈的密钥化 PRNG 确定性），在尽可能早的边界阻断上述每一种失效模式：

```mermaid
flowchart LR
    L1["1. Crate 边界<br/>#![forbid(unsafe_code)]<br/>生产代码 0 个 .unwrap()"]
    L2["2. 物理 NULL 排除<br/>DeviceAddr(NonZeroU64)<br/>DeviceBacking::{Empty, Allocated}"]
    L3["3. 领域标量新类型<br/>FiniteF32 / PositiveF32<br/>LogProbF32 / UnitIntervalF32"]
    L4["4. 零字节类型状态<br/>TypedTensor&lt;Finite&gt;<br/>TypedTensor&lt;MaskSafe&gt;<br/>TypedTensor&lt;Unverified&gt;"]
    L5["5. 零额外遍历锁存器<br/>4B DeviceNumericStatus<br/>仿射 VerifiedGrads&lt;'a&gt;"]

    L1 --> L2 --> L3 --> L4 --> L5
```

每一层均按**零热路径运行时开销**设计：幽灵标记（phantom marker）占用 `0` 字节，领域标量为 `#[repr(transparent)]` 的 4 字节/8 字节值，数值故障锁存器则是单个 4 字节 `AtomicU32`，每个优化器步仅检查一次。

---

## 3. 第一层 — `#![forbid(unsafe_code)]`、审计边界、零 `.unwrap()` 与 `clippy.toml`

### 3.1 Crate 根级 `#![forbid(unsafe_code)]` 与经审计的 Unsafe 边界表

十二个纯 Rust 核心 crate 在 crate 根部强制声明 `#![forbid(unsafe_code)]`：
`synop-dtype`、`synop-opschema`、`synop-graph`、`synop-autograd`、`synop-nn`、`synop-vision`、`synop-audio`、`synop-3d`、`synop-inspect`、`synop-model`、`synop-framework` 与 `synop-translate`。此外，`synop-compute` 内部的计算安全模块（`typed_tensor.rs`、`rng.rs`、`optim_ops.rs`、`kernels/` 与 `domains/`）同样强制执行 `#![forbid(unsafe_code)]`。

`unsafe` 被严格隔离在经过审计的硬件/操作系统/ABI 边界中：

| 边界 Crate / 模块 | 存在 `unsafe` 的原因 | 经审计的不变量 |
| :--- | :--- | :--- |
| `synop-hal::pal` | `dlopen` / `dlsym` 动态驱动加载、操作系统内存查询 | 符号指针空值检查；fork 纪元守卫 |
| `synop-hal::cpu` | 显式 AVX2+FMA+F16C 内联指令、Linux THP slab、MXCSR `DenormalGuard` | 分发前进行运行时 ISA 探测；切片边界检查 |
| `synop-hal::accel` | CUDA Driver/NVRTC/cuBLASLt、ROCm/HIP、Metal、Vulkan、TPU PJRT C API | 所有设备指针均封装于 `DeviceAddr`/`DeviceBacking` 中 |
| `synop-ffi` | 面向 C99/C++20/C#/Java/UE5/Unity 的 `extern "C"` 入口点 | 每个入口点均包裹在 `ffi_guard`（`PanicFirewall`）与 `NonNull` 校验之中 |
| `synop-node` / `src/python` | Node-API v9（`napi-rs`）与 PyO3 FFI 绑定 | 受检句柄；Rust panic 转换为 JS/Python 异常 |
| `synop-dist` / `synop-io` / `synop-serve` | 运行时 `libnccl.so.2`、mmap 检查点 I/O、底层内存池原语 | 访问前执行边界校验与头部魔数/对齐检查 |

### 3.2 生产代码零 `.unwrap()` 与工作区 `clippy.toml` 禁用 `partial_cmp`

生产代码路径绝不调用 `.unwrap()` 或 `.expect()`，而是返回强类型错误（`ComputeError`、`HalError`、`NonFiniteError`、`DomainScalarError`、`InspectError`、`TranslateError`）。

此外，仓库根目录的 `clippy.toml` 在整个工作区范围内禁用 `core::cmp::PartialOrd::partial_cmp`：

```toml
# clippy.toml
disallowed-methods = [
    { path = "core::cmp::PartialOrd::partial_cmp", reason = "Use FiniteF32/FiniteF64::cmp or validate finiteness + f32/f64::total_cmp to prevent silent NaN ordering corruption" },
]
```

**错误示范 — 被 Clippy 拒绝（若出现 `NaN` 会静默破坏 top-$k$ 路由）：**

```rust
// FAILS clippy (`disallowed_methods`): partial_cmp returns None on NaN,
// turning unwrap_or(Ordering::Equal) into arbitrary order corruption!
scores.sort_by(|a, b| b.partial_cmp(a).unwrap_or(std::cmp::Ordering::Equal));
```

**正确示范 — 通过编译并保证健全的全序比较：**

```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into FiniteF32, which implements Ord + Eq + Hash soundly.
let mut finite_scores: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite_scores.sort_by(|a, b| b.cmp(a));

// Option B: After validating finiteness with validate_slice_f32(&scores)?, use f32::total_cmp.
scores.sort_by(|a, b| b.total_cmp(a));
```

---

## 4. 第二层 — 物理 NULL 排除（`synop-hal`）与 FFI `PanicFirewall`（`synop-ffi`）

### 4.1 `DeviceAddr(NonZeroU64)` 与 `DeviceBacking::{Empty, Allocated}`

在 `synop-hal::core::types` 中，设备指针永远不可能静默等于 `0`：

- `DeviceAddr(core::num::NonZeroU64)`：`#[repr(transparent)]`，占 8 字节。`DeviceAddr::new(0)` 返回 `None`；`checked_add(offset)` 拒绝 `u64` 回绕溢出。
- `DeviceBacking`：从结构上将零字节视图与有效分配分离：
  - `DeviceBacking::Empty` —— 零字节张量，**完全不携带地址字段**。
  - `DeviceBacking::Allocated { addr: DeviceAddr, len: NonZeroUsize }` —— 物理非空指针与保证非零的字节长度成对绑定。
- `DeviceBacking::from_raw(raw_ptr, byte_len, op)` 在 `byte_len == 0` 时返回 `Ok(DeviceBacking::Empty)`，在二者均非零时返回 `Ok(DeviceBacking::Allocated { .. })`，而在 `byte_len > 0 && raw_ptr == 0` 时直接返回 **`Err(HalError::NullPointer { op })`**。

**错误示范 — 裸指针 + 长度允许非空缓冲区触发 NULL 解引用：**

```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 while byte_len == 4096!
    cuda_launch_raw(raw_ptr, byte_len); // Segfault or silent driver corruption
}
```

**正确示范 — 从结构上杜绝向内核启动传入 NULL：**

```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (raw_ptr == 0, byte_len > 0) immediately with Err(HalError::NullPointer).
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;

    // Must explicitly handle Empty vs Allocated; require_allocated() returns (DeviceAddr, NonZeroUsize).
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let non_zero_ptr: u64 = addr.get(); // Type-guaranteed != 0
    let non_zero_len: usize = len.get();
    let _ = (non_zero_ptr, non_zero_len);
    Ok(())
}
```

### 4.2 FFI `PanicFirewall` 与 1032 字节 `dlclose` 安全 TLS `ErrorSlot`

让 Rust panic 跨越 `extern "C"` 栈展开会立即导致未定义行为（UB）。更棘手的是，在动态加载的 `.so`/`.dll` 的 `thread_local!` 中存放堆分配的 `String`，当 Unity、UE5 或 JVM 通过 `dlclose` / `FreeLibrary` 卸载库而 TLS 析构器仍处于注册状态时，极易引发进程崩溃。

`synop-ffi` 在 `crates/synop-ffi/src/firewall.rs` 中同时解决了这两个问题：
1. **`ffi_guard`**：每个 `extern "C"` 入口点都在 `std::panic::catch_unwind(AssertUnwindSafe(f))` 中执行，将 `Ok(())` 映射为 `SYNOP_OK (0)`，将强类型错误映射为定宽 `SynopStatus` 状态码（`SYNOP_ERR_NULL_POINTER = 1`、`SYNOP_ERR_INVALID_ARG = 2`、`SYNOP_ERR_NON_FINITE = 3`、`SYNOP_ERR_OUT_OF_DOMAIN = 4`、`SYNOP_ERR_COMPUTE = 5`、`SYNOP_ERR_RL = 6`），并将任何未捕获的 panic 映射为 `SYNOP_ERR_PANIC (255)`。
2. **1032 字节 `Copy`（`!needs_drop`）TLS `ErrorSlot`**：
   ```rust
   #[repr(C)]
   #[derive(Clone, Copy)]
   pub struct ErrorSlot {
       pub code: SynopStatus, // 4 bytes
       pub len: u32,          // 4 bytes
       pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
   }
   // Compile-time proof: size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
   ```
   由于 `ErrorSlot` 零堆分配且满足 `!needs_drop`，它**无需任何 TLS 析构器**，因此对 `dlclose`/`FreeLibrary` 完全安全。
3. **诊断 C99 API**：调用方可通过 `synop_last_error_code()`、`synop_last_error_utf8(&out_len)` 与 `synop_clear_last_error()` 检查当前线程的错误信息（在 C++20 中封装为 `synop::last_error_code()`，在 C# 中为 `SynopSafety.LastErrorCode()`，在 Java 23 中为 `SynopRuntime.lastErrorCode()`）。

---

## 5. 第三层 — 领域标量新类型（`synop-dtype`）

传递裸 `f32` 超参数会招致除零错误（`eps = 0.0`）、负温度参数、越界 dropout 概率（`p = 1.5`）以及被破坏的正对数概率（`log_p = +0.2`，意味着 $p > 1$）。

`synop-dtype::finite` 定义了六种零开销 `#[repr(transparent)]` 新类型，在构造时通过 `try_new(...)` 一次性完成校验：

| 新类型 | 大小 | 不变量 | 辅助常量 / 方法 | 防止的缺陷类别 |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()`（`-0.0` → `+0.0`） | `ZERO`、`ONE`、`checked_add/sub/mul/div`、`Ord`/`Eq`/`Hash` | 奖励、损失、裁剪值中的静默 `NaN`/`Inf`；`-0.0` 哈希不一致 |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()`（`-0.0` → `+0.0`） | `ZERO`、`ONE`、`checked_add/sub/mul/div`、`Ord`/`Eq`/`Hash` | 高精度损失/优势值/指标污染 |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`、`EPS_1E8`、`ONE`、`as_finite()` | RMSNorm/Adam `eps`、采样 `temperature`、`max_norm` 中的除零错误 |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`、`ONE`、`as_finite()` | 负学习率、负权重衰减或负 KL 惩罚权重 |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`、`ONE`、`complement()`（`1.0 - v`） | 非法 dropout `p`、Adam `beta1`/`beta2`、`top_p`、GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`、`as_finite()` | 正对数概率（`p > 1`）或 `-Inf` 导致 GRPO/PPO/DPO 重要性比率崩溃 |

**错误示范 — 裸 `f32` 允许 `eps = 0.0` 或正对数概率直接流入数学内核：**

```rust
// Nothing stops a caller from passing eps = 0.0 or log_prob = +0.5!
let bad_eps = 0.0_f32;
let bad_logp = 0.5_f32; // mathematically impossible: exp(0.5) = 1.65 > 1.0
```

**正确示范 — 在边界强制执行领域不变量，下游零运行时开销：**

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;           // rejects 0.0, -1e-5, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed still in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN

    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

这六种类型在 C++20（`synop/safety.hpp`）、C#（`SynOP.Safety`）和 Java 23（`rs.synop.safety.DomainScalars`）中均有精确的 4B/8B 镜像类型。

---

## 6. 第四层 — 零字节幽灵类型状态：`TypedTensor<S>`（`synop-compute`）

简单粗暴的“处处禁止无穷大”规则会破坏标准 Transformer 注意力机制，因为因果掩码刻意在未来位置上叠加 `-Inf`，从而在 `softmax` 内部令 `exp(-Inf) == 0.0`。

SynOP 在 `crates/synop-compute/src/typed_tensor.rs` 中通过封闭的、**0 字节 `PhantomData` 类型状态**优雅地解决了这一矛盾：

```rust
#[repr(transparent)]
pub struct TypedTensor<M: NumericState = Finite> {
    inner: DenseTensor,
    _marker: PhantomData<M>,
}
// Enforced at compile time via `const _`:
// size_of::<TypedTensor<Finite>>()     == size_of::<DenseTensor>()
// size_of::<TypedTensor<MaskSafe>>()   == size_of::<DenseTensor>()
// size_of::<TypedTensor<Unverified>>() == size_of::<DenseTensor>()
```

### 6.1 精确状态转换表

| 源状态 | 操作 | 目标状态 | 所证明的不变量 / 语义 |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `TypedTensor<Unverified>` | 封装未经校验的 FFI/磁盘输入（零拷贝） |
| `TypedTensor<Unverified>` | `.verify_finite(&ctx, op)` | `TypedTensor<Finite>` | 拒绝 `NaN`、`+Inf` 与 `-Inf` |
| `TypedTensor<Unverified>` | `.verify_mask_safe(&ctx, op)` | `TypedTensor<MaskSafe>` | 拒绝 `NaN` 与 `+Inf`；允许 `-Inf` |
| `TypedTensor<Finite>` | `.into_mask_safe()` | `TypedTensor<MaskSafe>` | 零成本状态放宽（`Finite ⊂ MaskSafe`） |
| `TypedTensor<Finite>` + `Finite` | `add_finite(&ctx, &a, &b)` | `TypedTensor<Finite>` | 拒绝溢出至 `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `TypedTensor<MaskSafe>` | 上三角 `0.0` / `-Inf` 掩码 |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `TypedTensor<MaskSafe>` | 叠加因果/填充掩码；拒绝 `NaN` / `+Inf` |
| `TypedTensor<MaskSafe>` | `softmax_mask_safe(&ctx, &logits)` | `TypedTensor<Finite>` | **净化** `-Inf -> 0.0`（即使全 `-Inf` 行也变为 `0.0`，绝不产生 `NaN`） |
| `TypedTensor<MaskSafe>` | `log_softmax_mask_safe(&ctx, &logits)` | `TypedTensor<MaskSafe>` | 保持被掩码的 `-Inf` 条目为 `-Inf`；拒绝 `NaN` / `+Inf` |

### 6.2 Rust 演练：错误示范（编译报错）vs 正确示范（编译通过）

**错误示范 — 无法编译（`MaskSafe` 或 `Unverified` 不可能混入 `add_finite`）：**

```rust
use synop_compute::{add_finite, apply_additive_mask, ComputeContext, Finite, MaskSafe, TypedTensor};

fn broken_attention(ctx: &ComputeContext) {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5]).unwrap();
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2).unwrap();
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask).unwrap();

    // COMPILE ERROR [E0308]: expected `&TypedTensor<Finite>`, found `&TypedTensor<MaskSafe>`!
    // The compiler physically blocks `-Inf` masked logits from entering a finite residual add.
    let _leaked = add_finite(ctx, &masked, &scores);
}
```

**正确示范 — 先经由 `softmax_mask_safe` 将 `MaskSafe` 净化为 `Finite`：**

```rust
use synop_compute::{
    add_finite, apply_additive_mask, softmax_mask_safe, ComputeContext, ComputeResult, Finite,
    MaskSafe, TypedTensor,
};

fn safe_attention(ctx: &ComputeContext) -> ComputeResult<TypedTensor<Finite>> {
    let scores = TypedTensor::<Finite>::from_f32_slice(ctx, &[2, 2], &[1.0, 2.0, 0.5, 1.5])?;
    let mask = TypedTensor::<MaskSafe>::causal_mask_f32(ctx, 2)?;
    let masked: TypedTensor<MaskSafe> = apply_additive_mask(ctx, &scores, &mask)?;

    // Purifying transition: MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
    let probs: TypedTensor<Finite> = softmax_mask_safe(ctx, &masked)?;
    let residual = TypedTensor::<Finite>::zeros_f32(ctx, &[2, 2])?;

    // Compiles cleanly because `probs` is proven `Finite`!
    add_finite(ctx, &probs, &residual)
}
```

### 6.3 C++20 演练（`cpp/include/synop/tensor.hpp`，C++20 `requires`）

C++20 通过 8 字节 `static_assert(sizeof(TypedTensor<State>) == sizeof(void*))` 与 C++20 概念约束（`requires std::is_same_v<State, ...>`）强制执行完全相同的类型状态：

```cpp
#include "synop/synop.hpp"

void cpp_typestate_demo() {
    const int64_t dims[2] = {2, 2};
    const float scores[4] = {1.0f, 2.0f, 0.5f, 1.5f};

    auto fin  = synop::TypedTensor<synop::FiniteState>::from_f32_finite(scores, dims);
    auto mask = synop::TypedTensor<synop::MaskSafeState>::causal_mask_f32(2);
    if (!fin || !mask) return;

    auto masked = fin.value().apply_additive_mask(mask.value()); // TypedTensor<MaskSafeState>
    if (!masked) return;

    // BAD — COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`!
    // auto bad = masked.value().add_finite(fin.value());

    // GOOD — `softmax_mask_safe()` requires `MaskSafeState` and returns `TypedTensor<FiniteState>`.
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value()); // Compiles cleanly!
        (void)combined;
    }
}
```

C# 通过 `TypedTensor<FiniteState>`、`TypedTensor<MaskSafeState>`、`TypedTensor<UnverifiedState>` 以及 `TypedTensorOps` 中的扩展方法（`AddFinite`、`ApplyAdditiveMask`、`SoftmaxMaskSafe`、`LogSoftmaxMaskSafe`）精确镜像了这一编译期 API。

---

## 7. 第五层 — 无锁 4 字节 `DeviceNumericStatus` 锁存器与仿射 `VerifiedGrads<'a>`

### 7.1 为什么单独的 NaN 检查内核会损耗显存带宽

在 7B–70B 参数模型上，若在每个算子之后都启动一次独立的 `is_finite` 归约内核，HBM 带宽流量将直接翻倍，并引发频繁的 CPU–GPU 同步停顿。SynOP 使用一个 **4 字节无锁锁存器**（`synop_compute::DeviceNumericStatus`，CPU 上为单个 `AtomicU32`，GPU 上为 4 字节 `atomicOr` 标志）彻底消除了这两种开销：

| 位段 | 掩码 | 常量 | 含义 |
| :--- | :--- | :--- | :--- |
| Bit 31 | `0x8000_0000` | `FLAG_NAN` | 自上次清零以来至少观测到一个 `NaN` |
| Bit 30 | `0x4000_0000` | `FLAG_POS_INF` | 自上次清零以来至少观测到一个 `+Inf` |
| Bit 29 | `0x2000_0000` | `FLAG_NEG_INF` | 自上次清零以来至少观测到一个 `-Inf` |
| Bits 0..=28 | `0x1FFF_FFFF` | `OP_TAG_MASK` | 首个触发故障的 `op_tag` / `OpCode`（后续故障不会覆盖） |

计算内核仅通过一次 relaxed 原子写操作锁存故障（零主机/设备同步）。在优化器步边界处，`ctx.numeric_status().check_and_clear()` 以单次原子操作读取并清零全部 32 位。

### 7.2 单次消费的仿射 `VerifiedGrads<'a>` 与 `Optimizer::step_verified`

在 `crates/synop-autograd/src/optim.rs` 中，`VerifiedGrads<'a>` 是一个字段私有的**不可 `Copy`、不可 `Clone` 仿射能力令牌**：
- 它只能通过 `VerifiedGrads::verify(ctx, &grads)`、`VerifiedGrads::clip_and_verify(ctx, &mut grads, max_norm)`（在**单次融合内存遍历**中同时完成全局 L2 范数裁剪与有限性校验）或 `GradScaler::try_unscale_and_verify(ctx, &mut grads)` 构造。
- 由于其借用了 `&'a [DenseTensor]`，Rust 借用检查器会在校验与优化器步之间禁止对梯度进行任何修改。
- `Optimizer::step_verified(&mut self, params, grads: VerifiedGrads<'_>)` 按值**消费 `VerifiedGrads`**，使得未校验的权重更新与意外的双重步进在编译期均无法通过。

**错误示范 — 无法编译（不能伪造令牌，也不能重复步进）：**

```rust
// 1. COMPILE ERROR: private fields prevent constructing VerifiedGrads directly!
// let forged = VerifiedGrads { grads: &grads, total_norm: FiniteF32::ONE };

// 2. COMPILE ERROR [E0382]: use of moved value `verified` (prevents accidental double-step)!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // <-- rejected by Rust borrow checker!
```

**正确示范 — 事务性 AMP 步进 + 结合 `GradScaler` 与 `synop-inspect` 的无损 NaN 恢复：**

```rust
use synop_autograd::{GradScaler, Optimizer};
use synop_compute::{ComputeContext, ComputeResult, DenseTensor};
use synop_inspect::NormChecker;

fn train_step_amp<O: Optimizer>(
    ctx: &ComputeContext,
    scaler: &mut GradScaler,
    opt: &mut O,
    params: &mut [&mut DenseTensor],
    grads: &mut [DenseTensor],
    step: usize,
) -> ComputeResult<bool> {
    // Unscales by 1/scale, checks DeviceNumericStatus + gradient finiteness.
    // On NaN/Inf: backs off `scaler.scale`, clears latch, increments `skipped_steps`, returns Ok(None).
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            // Consumes the affine VerifiedGrads token; weights only mutate when 100% proven finite.
            opt.step_verified(params, verified)?;
            Ok(true)
        }
        None => {
            // Clean recovery: weights and optimizer moments were NEVER touched.
            let checker = NormChecker::default();
            for (idx, g) in grads.iter().enumerate() {
                if let Ok(slice) = g.as_host_f32() {
                    let m = checker.compute_tensor_norms(slice, None);
                    if m.nan_count > 0 || m.pos_inf_count > 0 || m.neg_inf_count > 0 {
                        eprintln!(
                            "[step {step}] skipped update: grad[{idx}] had {} NaN, {} +Inf, {} -Inf; new loss scale={}",
                            m.nan_count, m.pos_inf_count, m.neg_inf_count, scaler.scale
                        );
                    }
                }
            }
            Ok(false)
        }
    }
}
```
（对于 Layer 2 的 `synop_tensor::Tensor` 句柄，`synop_inspect::scan_non_finite(ctx, &tensor)` 也提供了直接的只读 `(nan_count, inf_count)` 扫描接口。）

---

## 8. 确定性密钥化 PRNG（`PhiloxRng` + `RngDomain`）

全局可变 RNG（`torch.manual_seed`）会将本应相互独立的子系统强耦合在一起：修改 dropout 比例或添加一次随机探针日志，就会悄然改变下游的权重初始化与数据洗牌顺序。

`synop-dtype::rng` 实现了基于计数器的 **Philox-4x32-10**（`Philox4x32`、`PhiloxKey`、`PhiloxRng`），提供四项数学保障：
1. **显式 `RngDomain` 隔离**：将不同的 64 位域标签折叠进 10 轮 Philox 混合（`PhiloxKey::from_seed_domain`），即使使用相同的用户种子，各子系统之间也绝无密钥流碰撞：
   `WEIGHT_INIT`、`DROPOUT`、`DIFFUSION_INIT`、`DIFFUSION_STEP`、`DIFFUSION_TIMESTEP`、`DLM_CORRUPT`、`DLM_SAMPLE`、`DLM_REMASK`、`TOKEN_SAMPLE`、`SPEC_VERIFY`、`DATA_SHUFFLE`、`SKETCH_LINALG` 与 `TELEMETRY`。
2. **密码学级子流派生（`fork`）**：`rng.fork(rank_id)` 或 `rng.fork(layer_idx)` 可在任意数量的 GPU 或线程间确定性地派生彼此不相关的随机流。
3. **零取模偏差**：`next_bounded_u32` / `next_bounded_u64` 与 `shuffle` 采用 Lemire 精确高位乘法拒绝采样法。
4. **杜绝 `ln(0)` 崩溃与完整 53 位精度**：`next_open01_f64()` 严格映射到开区间 `(0.0, 1.0)`（对 Box-Muller 高斯采样与 Gumbel-Max `-ln(-ln(u))` 完全安全），避免超大词表上的 24 位分类量化偏差。

```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer child stream: unaffected by how many draws happen in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Fisher-Yates shuffle
let _ = (u, indices);
```

当 `synop-translate` 导入包含有状态 `torch.randn(...)` 调用的 PyTorch 模型时，`DialectVerifier`（规范模式）与 `SourceRewriter`（混合重写模式）都会自动将这些调用提升为显式密钥化的 `PhiloxRng` / `jax.random.split` 随机流。

---

## 9. 安全不变量速查表

| 层级 | 机制 | 强制时机 | 热路径开销 | 主责 Crate |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`、零 `.unwrap()`、`clippy.toml` 禁用 `partial_cmp` | 编译期 | `0` | 全部 12 个纯 Rust 核心 crate |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | 编译期 + 边界 | `0` 额外字节（`NonZero` niche 优化） | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall`（`ffi_guard`）+ 1032B `Copy` TLS `ErrorSlot` | 运行时边界 | 每次 FFI 调用清零 1 个 TLS 槽 | `synop-ffi` |
| **L3** | `FiniteF32`、`FiniteF64`、`PositiveF32`、`NonNegativeF32`、`UnitIntervalF32`、`LogProbF32` | 构造期 + 编译期 | `0`（`#[repr(transparent)]`，4B/8B） | `synop-dtype` |
| **L4** | `TypedTensor<Unverified \| Finite \| MaskSafe>`（`PhantomData`） | 编译期 + 入口 | `0` 字节（`size_of == DenseTensor`） | `synop-compute`、`cpp`、`csharp`、`jvm` |
| **L5** | 4B `DeviceNumericStatus` + 仿射 `VerifiedGrads<'a>` + `step_verified` | 单次融合遍历 + 编译期 | `0` 次额外内存遍历 | `synop-compute`、`synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire 拒绝采样 | 构造期 + 显式密钥 | 4 字块缓存（轮数减少 4×） | `synop-dtype` |

---

## 10. 常见问题与故障排查

- **`TypedTensor<S>` 会增加内存或运行时开销吗？**
  不会。`TypedTensor<S>` 是带有 0 字节 `PhantomData<S>` 标记的 `#[repr(transparent)]` 类型（Rust 中通过 `const _` 断言证明其大小与 `DenseTensor` 完全相同，C++20 中通过 `static_assert(sizeof == sizeof(void*))` 证明其为 8 字节）。校验仅在外部入口或状态转换边界运行。
- **为什么 `softmax_mask_safe` 在全 `-Inf` 行上会成功返回而不是输出 `NaN`？**
  在带填充的可变长度批次中，完全被填充的 query 行可能会使所有 key 都被掩码为 `-Inf`。标准的 `exp(x - max)` 会计算 `exp(-Inf - (-Inf)) = exp(NaN) = NaN`。`softmax_mask_safe` 显式地将全 `-Inf` 行映射为精确的 `0.0` 概率，从而确保返回的 `TypedTensor<Finite>` 不变量始终成立。
- **Clippy 拒绝了我的 `.partial_cmp()` 调用——应该改写为什么？**
  先校验有限性（`FiniteF32::try_new` 或 `validate_slice_f32`），然后使用 `FiniteF32::cmp` 或 `f32::total_cmp` / `f64::total_cmp`。
- **在 C++20、C# 或 Java 中如何诊断 `SYNOP_ERR_NON_FINITE`（错误码 `3`）？**
  检查线程局部诊断信息（`synop::Expected` / `SynopResult` 中的 `err.message` 或 `synop_last_error_utf8`），并调用 `numeric_status_snapshot()`（获取 `has_nan`、`has_pos_inf`、`has_neg_inf`、`first_op_tag`），排查完成后再调用 `numeric_status_clear()` 清零。
- **何时应使用 `VerifiedGrads::clip_and_verify`，何时应使用 `GradScaler::try_unscale_and_verify`？**
  在 FP32/BF16 训练中，若希望在单次遍历内同时完成 L2 梯度裁剪与有限性校验，请使用 `VerifiedGrads::clip_and_verify`。在 FP16 AMP 训练中，请使用 `GradScaler::try_unscale_and_verify`，以便在借用 `&mut params` 之前原子性地完成动态损失缩放反缩放、溢出检测、自动回退与跳过更新。
