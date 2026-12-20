# 02 — 安全与数值完整性架构

:::tldr
- **目标** | 在全部 6 种语言中消除 NULL 设备指针、静默 NaN/Inf 传播、受损的优化器动量以及全局 RNG 漂移。
- **路径** | 5 层防御流水线 -> Typestate 与训练步时序 -> 不安全模式与 SynOP 对比 -> FFI PanicFirewall 与 PhiloxRng -> 深度参考。
- **保证** | 零热路径运行时税：`0` 字节幽灵 typestate、`#[repr(transparent)]` 4B/8B 标量，以及单个 4B `AtomicU32` 故障锁存器。
:::

---

## 1. 5 层防御流水线

SynOP 通过五层叠加防御与显式密钥 PRNG 确定性，在最早的编译期或边界关口截断数值与内存故障。

```mermaid
flowchart TD
    L1["1. Crate 边界<br/>#![forbid(unsafe_code)] · clippy.toml"]:::copper
    L2["2. 物理 NULL 与 FFI<br/>DeviceBacking · 1032B PanicFirewall"]:::teal
    L3["3. 领域标量新类型<br/>FiniteF32 · PositiveF32 · LogProbF32"]:::teal
    L4["4. 零字节 Typestate<br/>TypedTensor&lt;Unverified · MaskSafe · Finite&gt;"]:::teal
    L5["5. 故障锁存器与仿射令牌<br/>4B DeviceNumericStatus · VerifiedGrads&lt;'a&gt;"]:::copper

    L1 --> L2 --> L3 --> L4 --> L5
```

| 生产故障模式 | 传统框架根因 | SynOP 防御层 | 主责 Crate |
| :--- | :--- | :--- | :--- |
| **NULL / 零字节设备解引用** | OOM 或空视图（`[0, 768]`）将 `0x0` 传入 C/CUDA 内核 | **L2**：`DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | `synop-hal` |
| **因果 `-Inf` 泄漏 / 全 `-Inf` NaN** | 掩码 logits 进入线性层或 `exp(-Inf)/0 = NaN` | **L4**：`TypedTensor<MaskSafe>` 经 `softmax_mask_safe` 净化为 `Finite` | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **NaN 污染优化器动量** | 未校验的 `optimizer.step()` 将 AdamW `(m, v)` 锁死为 `NaN` | **L5**：4B `DeviceNumericStatus` + 仿射令牌 `VerifiedGrads<'a>` + `GradScaler` | `synop-compute`, `synop-autograd` |
| **全局可变 RNG 漂移** | `torch.manual_seed` 耦合 dropout、日志与 rank 分片 | **PRNG**：`PhiloxRng` + 13 个 `RngDomain` 标签 + 密码学 `fork()` | `synop-dtype`, `synop-translate` |
| **NaN 静默排序与 `.unwrap()` panic** | `partial_cmp` 遇 `NaN` 返回 `None`，破坏 top-$k$ 路由 | **L1**：`#![forbid(unsafe_code)]`、零 `.unwrap()`、`clippy.toml` 禁用 `partial_cmp` | 12 个核心 Crate + `clippy.toml` |

---

## 2. 编译期 Typestate 与运行时执行时序

### Typestate 状态转换（`TypedTensor<S>`）

`TypedTensor<S>`（`crates/synop-compute/src/typed_tensor.rs`）是在 `DenseTensor` 之上叠加 `0` 字节 `PhantomData<S>` 的 `#[repr(transparent)]` 封装（Rust 中 `size_of::<TypedTensor<S>>() == size_of::<DenseTensor>()`；C++20 中为 `8` 字节）。

```mermaid
stateDiagram-v2
    direction LR
    state "TypedTensor&lt;Unverified&gt;<br/>原始 FFI / 磁盘入口" as Unverified
    state "TypedTensor&lt;MaskSafe&gt;<br/>允许 -Inf；禁止 NaN/+Inf" as MaskSafe
    state "NonFiniteError<br/>拒绝 NaN 或 Inf" as NonFiniteError
    state "TypedTensor&lt;Finite&gt;<br/>100% 有限值" as Finite

    [*] --> Unverified : from_raw()
    Unverified --> MaskSafe : verify_mask_safe()
    Unverified --> NonFiniteError : NaN / Inf
    Unverified --> Finite : verify_finite()
    MaskSafe --> Finite : softmax_mask_safe()
```

### 训练步执行时序

内核仅通过一次 relaxed 4 字节原子写入（`DeviceNumericStatus`）记录数值故障，单算子零主机同步。`VerifiedGrads<'a>` 在优化器边界读取并清空锁存器一次，确保权重只在梯度经验证有限时更新。

```mermaid
sequenceDiagram
    autonumber
    participant Host as 主机 Host
    participant Kern as Autograd / 内核
    participant Latch as DeviceNumericStatus (4B)
    participant Grads as VerifiedGrads&lt;'a&gt;
    participant Opt as 优化器

    Host->>Kern: 前向与反向传播
    Kern->>Latch: 遇 NaN/Inf 时执行 atomicOr(flags | op_tag)
    Host->>Grads: clip_and_verify() / try_unscale_and_verify()
    Grads->>Latch: check_and_clear() (原子交换)
    Latch-->>Grads: 正常 (0) 或故障掩码 + 首个 op_tag
    Note over Grads,Opt: 发生故障时：GradScaler 下调缩放因子、清空锁存器并返回 None（权重保持不变）
    Grads->>Opt: step_verified(params, verified) [消费令牌]
    Opt-->>Host: 使用经证明有限的梯度更新权重
```

### 五步安全生命周期

:::steps
#### 1. 强制 Crate 边界与全序比较

12 个纯 Rust Crate（`synop-dtype`、`synop-opschema`、`synop-graph`、`synop-autograd`、`synop-nn`、`synop-vision`、`synop-audio`、`synop-3d`、`synop-inspect`、`synop-model`、`synop-framework`、`synop-translate`）及 `synop-compute` 的安全模块（`typed_tensor.rs`、`rng.rs`、`optim_ops.rs`、`kernels/`、`domains/`）均强制启用 `#![forbid(unsafe_code)]`。生产代码统一返回类型化错误（`ComputeError`、`HalError`、`NonFiniteError`、`DomainScalarError`、`InspectError`、`TranslateError`），零 `.unwrap()`，且工作区 `clippy.toml` 禁止 `core::cmp::PartialOrd::partial_cmp`。

#### 2. 用 `DeviceBacking` 封装设备内存

`synop-hal::core::types` 定义 8 字节 `DeviceAddr(NonZeroU64)`（支持溢出检查 `checked_add`）与 `DeviceBacking::{Empty, Allocated { addr: DeviceAddr, len: NonZeroUsize }}`。调用 `DeviceBacking::from_raw(raw_ptr, byte_len, op)` 会区分空视图（`byte_len == 0`）与有效分配，并在 `byte_len > 0 && raw_ptr == 0` 时立即返回 `Err(HalError::NullPointer { op })`。

#### 3. 将超参数校验为领域标量

在 API 边界通过 `try_new(...)` 一次性构造 `#[repr(transparent)]` 标量；C++20（`synop/safety.hpp`）、C#（`SynOP.Safety`）与 Java 23（`rs.synop.safety.DomainScalars`）暴露完全一致的 4B/8B 内存布局。

```rust
use synop_dtype::{DomainScalarError, LogProbF32, PositiveF32, UnitIntervalF32};

fn configure_rl_step(eps: f32, dropout: f32, token_lp: f32) -> Result<(), DomainScalarError> {
    let eps = PositiveF32::try_new(eps)?;            // rejects <= 0.0, NaN, +Inf
    let drop_p = UnitIntervalF32::try_new(dropout)?; // rejects < 0.0 or > 1.0
    let keep_p = drop_p.complement();                // guaranteed in [0.0, 1.0]
    let logp = LogProbF32::try_new(token_lp)?;       // rejects > 0.0, -Inf, NaN
    let _ = (eps.get(), keep_p.get(), logp.get());
    Ok(())
}
```

#### 4. 传播 `TypedTensor<S>` 状态转换

每次状态转换均在 Rust、C++20（`requires std::is_same_v<State, ...>`）与 C#（`TypedTensorOps` 扩展方法）的编译期完成校验。

| 起始状态 | 操作 | 目标状态 | 保证 |
| :--- | :--- | :--- | :--- |
| `DenseTensor` | `TypedTensor::<Unverified>::from_raw(t)` | `Unverified` | 零拷贝入口封装 |
| `Unverified` | `.verify_finite(&ctx, op)` | `Finite` | 拒绝 `NaN`、`+Inf`、`-Inf` |
| `Unverified` | `.verify_mask_safe(&ctx, op)` | `MaskSafe` | 拒绝 `NaN`、`+Inf`；允许 `-Inf` |
| `Finite` | `.into_mask_safe()` | `MaskSafe` | 零开销放宽（`Finite ⊂ MaskSafe`） |
| `Finite` + `Finite` | `add_finite(&ctx, &a, &b)` | `Finite` | 拒绝溢出至 `±Inf` |
| — | `TypedTensor::<MaskSafe>::causal_mask_f32(&ctx, seq)` | `MaskSafe` | 上三角 `0.0` / `-Inf` 因果掩码 |
| `Finite` + `MaskSafe` | `apply_additive_mask(&ctx, &scores, &mask)` | `MaskSafe` | 拒绝 `NaN` / `+Inf` |
| `MaskSafe` | `softmax_mask_safe(&ctx, &logits)` | `Finite` | 将 `-Inf` 净化为 `0.0`（全 `-Inf` 行输出 `0.0`，绝不产生 `NaN`） |
| `MaskSafe` | `log_softmax_mask_safe(&ctx, &logits)` | `MaskSafe` | 保留 `-Inf`；拒绝 `NaN` / `+Inf` |

#### 5. 通过 `DeviceNumericStatus` 与 `VerifiedGrads<'a>` 提交更新

`DeviceNumericStatus` 将故障标志压缩进单个 4 字节 `AtomicU32`（或 GPU `atomicOr`）：Bit 31（`0x8000_0000`，`FLAG_NAN`）、Bit 30（`0x4000_0000`，`FLAG_POS_INF`）、Bit 29（`0x2000_0000`，`FLAG_NEG_INF`）及 Bits 0..=28（`0x1FFF_FFFF`，`OP_TAG_MASK` 保留首个触发故障的 `OpCode`）。通过 `VerifiedGrads::verify`、`VerifiedGrads::clip_and_verify`（单次融合 L2 范数 + 有限性遍历）或 `GradScaler::try_unscale_and_verify`（AMP）构造不可 `Copy`、不可 `Clone` 的仿射令牌。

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
    // Unscales by 1/scale and checks DeviceNumericStatus + gradient finiteness.
    match scaler.try_unscale_and_verify(ctx, grads)? {
        Some(verified) => {
            opt.step_verified(params, verified)?; // Consumes affine token; weights mutate only when finite
            Ok(true)
        }
        None => {
            // Weights and optimizer moments were never touched; diagnose offending tensors.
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

对于 Layer 2 `synop_tensor::Tensor` 句柄，`synop_inspect::scan_non_finite(ctx, &tensor)` 提供直接只读的 `(nan_count, inf_count)` 扫描。
:::

---

## 3. 不安全模式 vs SynOP 保证

### 1. 排序与 `clippy.toml` `partial_cmp` 禁令

:::compare
@col bad NaN 静默 `partial_cmp`（被 Clippy 拦截）
```rust
// FAILS clippy (`disallowed_methods`):
// partial_cmp returns None on NaN, turning
// unwrap_or(Ordering::Equal) into top-k corruption.
scores.sort_by(|a, b| {
    b.partial_cmp(a)
        .unwrap_or(std::cmp::Ordering::Equal)
});
```

@col good 通过 `FiniteF32` 或 `total_cmp` 实现全序排序
```rust
use synop_dtype::FiniteF32;

// Option A: Validate once into Ord + Eq + Hash FiniteF32.
let mut finite: Vec<FiniteF32> = raw
    .iter()
    .map(|&v| FiniteF32::try_new(v))
    .collect::<Result<_, _>>()?;
finite.sort_by(|a, b| b.cmp(a));

// Option B: After validate_slice_f32(&scores)?, sort totally.
scores.sort_by(|a, b| b.total_cmp(a));
```
:::

### 2. 原始设备指针 vs `DeviceBacking`

:::compare
@col bad 未校验的 `u64` 指针与长度
```rust
fn launch_kernel(raw_ptr: u64, byte_len: usize) {
    // Nothing prevents raw_ptr == 0 with byte_len == 4096.
    // Dereferences NULL inside GPU/C kernel.
    cuda_launch_raw(raw_ptr, byte_len);
}
```

@col good `DeviceBacking::from_raw` + `NonZeroU64`
```rust
use synop_hal::{DeviceBacking, HalResult};

fn prepare_kernel_arg(raw_ptr: u64, byte_len: usize) -> HalResult<()> {
    // Rejects (0, >0) immediately with HalError::NullPointer.
    let backing = DeviceBacking::from_raw(raw_ptr, byte_len, "prepare_kernel_arg")?;
    let (addr, len) = backing.require_allocated("prepare_kernel_arg")?;
    let (_non_zero_ptr, _non_zero_len) = (addr.get(), len.get());
    Ok(())
}
```
:::

### 3. 未校验更新与掩码泄漏 vs Typestate + 仿射令牌

:::compare
@col bad 泄漏 `MaskSafe` 或重复执行优化器步进
```rust
// 1. COMPILE ERROR [E0308]: MaskSafe cannot enter add_finite!
let masked = apply_additive_mask(&ctx, &scores, &mask)?;
let _leaked = add_finite(&ctx, &masked, &scores);

// 2. COMPILE ERROR: private fields block forging VerifiedGrads;
//    [E0382] blocks double-stepping after move!
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
opt.step_verified(&mut params, verified)?; // rejected!
```

@col good `softmax_mask_safe` 净化 + 单次消费 `step_verified`
```rust
// 1. Purify MaskSafe -> Finite (`-Inf` becomes exact `0.0`).
let masked: TypedTensor<MaskSafe> = apply_additive_mask(&ctx, &scores, &mask)?;
let probs: TypedTensor<Finite> = softmax_mask_safe(&ctx, &masked)?;
let residual = TypedTensor::<Finite>::zeros_f32(&ctx, &[2, 2])?;
let _out: TypedTensor<Finite> = add_finite(&ctx, &probs, &residual)?;

// 2. Borrow-checked, single-use affine optimizer update.
let verified = VerifiedGrads::clip_and_verify(&ctx, &mut grads, PositiveF32::ONE)?;
opt.step_verified(&mut params, verified)?;
```
:::

:::details C++20 等价写法（`cpp/include/synop/tensor.hpp`，`requires` Concepts）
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

    // COMPILE ERROR: `add_finite` requires `std::is_same_v<State, FiniteState>`
    // auto bad = masked.value().add_finite(fin.value());

    // Compiles: `softmax_mask_safe()` requires `MaskSafeState` -> returns `TypedTensor<FiniteState>`
    auto probs = masked.value().softmax_mask_safe();
    if (probs) {
        auto combined = probs.value().add_finite(fin.value());
        (void)combined;
    }
}
```
:::

---

## 4. FFI PanicFirewall 与密钥确定性

Rust panic 跨 `extern "C"` 展开属于未定义行为（UB），而堆分配的 TLS 字符串在 Unity、UE5 或 JVM 调用 `dlclose`/`FreeLibrary` 时会触发崩溃。此外，全局可变 RNG 会破坏多 worker 间的逐比特复现能力。

:::cards
@card [FIREWALL] `ffi_guard`（`synop-ffi`）
使用 `catch_unwind(AssertUnwindSafe(f))` 包裹每个 `extern "C"` 入口，将类型化错误映射为 `SynopStatus`（`0..6`），将意外 panic 映射为 `SYNOP_ERR_PANIC (255)`。

@card [TLS] 1032B `!needs_drop` `ErrorSlot`
定长 `#[repr(C)]` `Copy` 缓冲区，零堆分配、零 TLS 析构器，通过 `synop_last_error_code()`、`synop_last_error_utf8(&out_len)` 与 `synop_clear_last_error()` 读取。

@card [PRNG] Philox-4x32-10 + `RngDomain`
13 个显式 64 位域（`PhiloxKey::from_seed_domain`）、密码学 `fork(id)`、Lemire 拒绝采样（`next_bounded_u32/u64`、`shuffle`）以及 `(0.0, 1.0)` 内的 53 位 `next_open01_f64()`。

@card [TRANSLATE] 自动 RNG 提升
`synop-translate`（`DialectVerifier` 与 `SourceRewriter`）自动将有状态的 `torch.randn(...)` 调用提升为显式密钥的 `PhiloxRng` / `jax.random.split` 流。
:::

:::compare
@col a 1032 字节 `dlclose` 安全 TLS `ErrorSlot`（`crates/synop-ffi/src/firewall.rs`）
```rust
#[repr(C)]
#[derive(Clone, Copy)]
pub struct ErrorSlot {
    pub code: SynopStatus, // 4 bytes
    pub len: u32,          // 4 bytes
    pub msg: [u8; 1024],   // 1024 bytes (NUL-terminated UTF-8)
}
// Compile-time proof:
// size_of::<ErrorSlot>() == 1032 && !needs_drop::<ErrorSlot>()
```

@col b 域隔离 `PhiloxRng` 与子流派生（`synop-dtype::rng`）
```rust
use synop_dtype::{PhiloxRng, RngDomain};

let mut init_rng = PhiloxRng::from_seed(2026, RngDomain::WEIGHT_INIT);
let mut drop_rng = PhiloxRng::from_seed(2026, RngDomain::DROPOUT);

// Independent per-layer stream: unaffected by draws in other layers.
let mut layer3_drop = drop_rng.fork(3);
let u = layer3_drop.next_open01_f64(); // strictly in (0.0, 1.0)
let mut indices = [0usize, 1, 2, 3, 4];
init_rng.shuffle(&mut indices);       // unbiased Lemire Fisher-Yates
```
:::

---

## 5. 深度参考

:::details 经审计的 Unsafe 边界与安全不变量矩阵
### 经审计的 `unsafe` 边界

| 边界 Crate / 模块 | 存在 `unsafe` 的原因 | 经审计的不变量 |
| :--- | :--- | :--- |
| `synop-hal::pal` | `dlopen` / `dlsym` 动态驱动加载、OS 内存查询 | 符号指针空检查；fork epoch 守卫 |
| `synop-hal::cpu` | 显式 AVX2+FMA+F16C 内联指令、Linux THP slab、MXCSR `DenormalGuard` | 分发前运行时 ISA 探测；切片边界检查 |
| `synop-hal::accel` | CUDA Driver/NVRTC/cuBLASLt、ROCm/HIP、Metal、Vulkan、TPU PJRT C API | 所有设备指针均封装为 `DeviceAddr`/`DeviceBacking` |
| `synop-ffi` | 面向 C99/C++20/C#/Java/UE5/Unity 的 `extern "C"` 入口 | 每个入口均包裹 `ffi_guard`（`PanicFirewall`）+ `NonNull` |
| `synop-node` / `src/python` | Node-API v9（`napi-rs`）与 PyO3 FFI 绑定 | 句柄校验；Rust panic 转为 JS/Python 异常 |
| `synop-dist` / `synop-io` / `synop-serve` | 运行时 `libnccl.so.2`、mmap 检查点 I/O、底层池原语 | 访问前执行边界校验与头部魔数/对齐检查 |

### 安全不变量总览

| 层级 | 机制 | 强制时机 | 热路径开销 | 主责 Crate |
| :--- | :--- | :--- | :--- | :--- |
| **L1** | `#![forbid(unsafe_code)]`、零 `.unwrap()`、`clippy.toml` `partial_cmp` 禁令 | 编译期 | `0` | 12 个纯 Rust 核心 Crate |
| **L2** | `DeviceAddr(NonZeroU64)` + `DeviceBacking::{Empty, Allocated}` | 编译期 + 边界 | `0` 额外字节（`NonZero` niche） | `synop-hal` |
| **L2 (FFI)** | `PanicFirewall`（`ffi_guard`）+ 1032B `Copy` TLS `ErrorSlot` | 运行时边界 | 每次 FFI 调用 1 次 TLS 单元清零 | `synop-ffi` |
| **L3** | `FiniteF32`、`FiniteF64`、`PositiveF32`、`NonNegativeF32`、`UnitIntervalF32`、`LogProbF32` | 构造期 + 编译期 | `0`（`#[repr(transparent)]`，4B/8B） | `synop-dtype` |
| **L4** | `TypedTensor<Unverified / MaskSafe / Finite>`（`PhantomData`） | 编译期 + 入口 | `0` 字节（`size_of == DenseTensor`） | `synop-compute`, `cpp`, `csharp`, `jvm` |
| **L5** | 4B `DeviceNumericStatus` + 仿射 `VerifiedGrads<'a>` + `step_verified` | 单次融合遍历 + 编译期 | `0` 额外内存遍历 | `synop-compute`, `synop-autograd` |
| **PRNG** | `PhiloxRng` + `RngDomain` + `fork()` + Lemire 拒绝采样 | 构造期 + 显式密钥 | 4 字块缓存（轮数减少 4x） | `synop-dtype` |
:::

:::details 领域标量新类型、C99 状态码与常见问题
### 领域标量新类型（`synop-dtype::finite`）

| 新类型 | 大小 | 不变量 | 辅助方法 / 常量 | 阻止的缺陷类别 |
| :--- | :---: | :--- | :--- | :--- |
| `FiniteF32` | 4B | `!is_nan() && !is_infinite()`（`-0.0` -> `+0.0`） | `ZERO`、`ONE`、`checked_add/sub/mul/div`、`Ord`/`Eq`/`Hash` | 奖励、损失、裁剪中的静默 `NaN`/`Inf`；`-0.0` 哈希不匹配 |
| `FiniteF64` | 8B | `!is_nan() && !is_infinite()`（`-0.0` -> `+0.0`） | `ZERO`、`ONE`、`checked_add/sub/mul/div`、`Ord`/`Eq`/`Hash` | 高精度损失/优势/指标损坏 |
| `PositiveF32` | 4B | `v.is_finite() && v > 0.0` | `EPS_1E5`、`EPS_1E8`、`ONE`、`as_finite()` | RMSNorm/Adam `eps`、`temperature`、`max_norm` 除零 |
| `NonNegativeF32` | 4B | `v.is_finite() && v >= 0.0` | `ZERO`、`ONE`、`as_finite()` | 负学习率、负权重衰减或负 KL 惩罚系数 |
| `UnitIntervalF32` | 4B | `0.0 <= v <= 1.0` | `ZERO`、`ONE`、`complement()`（`1.0 - v`） | 非法 dropout `p`、Adam `beta1`/`beta2`、`top_p`、GAE `lambda` |
| `LogProbF32` | 4B | `v.is_finite() && v <= 0.0` | `ZERO`、`as_finite()` | 正对数概率（$p > 1$）或 `-Inf` 导致 GRPO/PPO/DPO 比率崩溃 |

### C99 `SynopStatus` 状态码与 `RngDomain` 标签

| 常量 | 码值 | 诊断封装 |
| :--- | :---: | :--- |
| `SYNOP_OK` | `0` | 成功 |
| `SYNOP_ERR_NULL_POINTER` | `1` | C99：`synop_last_error_code()` / `synop_last_error_utf8(&out_len)` / `synop_clear_last_error()` |
| `SYNOP_ERR_INVALID_ARG` | `2` | C++20：`synop::last_error_code()`、`synop::Expected<T>` 中的 `err.message` |
| `SYNOP_ERR_NON_FINITE` | `3` | 查询 `numeric_status_snapshot()`（`has_nan`、`has_pos_inf`、`has_neg_inf`、`first_op_tag`）后调用 `numeric_status_clear()` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4` | C#：`SynopSafety.LastErrorCode()`、`SynopResult` |
| `SYNOP_ERR_COMPUTE` | `5` | Java 23：`SynopRuntime.lastErrorCode()` |
| `SYNOP_ERR_RL` | `6` | RL 训练器桥接错误 |
| `SYNOP_ERR_PANIC` | `255` | 由 `ffi_guard` 捕获的 Rust panic |

全部 13 个 `RngDomain` 标签：`WEIGHT_INIT`、`DROPOUT`、`DIFFUSION_INIT`、`DIFFUSION_STEP`、`DIFFUSION_TIMESTEP`、`DLM_CORRUPT`、`DLM_SAMPLE`、`DLM_REMASK`、`TOKEN_SAMPLE`、`SPEC_VERIFY`、`DATA_SHUFFLE`、`SKETCH_LINALG`、`TELEMETRY`。

### 关键边界规则

- **`softmax_mask_safe` 中的全 `-Inf` 行**：标准 `exp(x - max)` 在全填充查询行上会算出 `exp(-Inf - (-Inf)) = NaN`。`softmax_mask_safe` 将全 `-Inf` 行映射为精确 `0.0`，维持 `TypedTensor<Finite>`。
- **`clip_and_verify` 与 `GradScaler::try_unscale_and_verify` 的选择**：FP32/BF16 单次融合 L2 裁剪与校验使用 `VerifiedGrads::clip_and_verify`；FP16 AMP 动态反缩放、溢出回退与原子跳过步进使用 `GradScaler::try_unscale_and_verify`。
:::

:::details 验证命令
```bash
# 1. Core safety layers: Domain scalars, DeviceBacking, TypedTensor<S>, DeviceNumericStatus, VerifiedGrads
CUDA_VISIBLE_DEVICES= cargo test -p synop-dtype -p synop-hal -p synop-compute -p synop-autograd

# 2. Enforce workspace clippy.toml ban on partial_cmp
CUDA_VISIBLE_DEVICES= cargo clippy -p synop-dtype -p synop-compute -p synop-autograd -- -D warnings

# 3. FFI PanicFirewall, C++20 (-fno-exceptions -fno-rtti) TypedTensor, C#, and Java 23 parity
CUDA_VISIBLE_DEVICES= cargo test -p synop-ffi
CUDA_VISIBLE_DEVICES= cargo build -p synop-ffi && cmake -S cpp -B cpp/build && cmake --build cpp/build -j && ctest --test-dir cpp/build --output-on-failure
CUDA_VISIBLE_DEVICES= dotnet test csharp/SynOP.sln
CUDA_VISIBLE_DEVICES= GRADLE_OPTS="-Xmx2g -Dorg.gradle.daemon=false" gradle -p jvm check
```
:::
