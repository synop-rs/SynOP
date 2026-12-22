# 多编程语言支持与跨语言 ABI

:::tldr
- **目标（多编程语言支持）** | 无需为每种语言把深度学习引擎核心重写 6 遍，而是让**单个 Rust 核心在 Python · TypeScript · C99/C++20 · C#/Unity · Java 23/Kotlin · Rust 6 种开发语言中以一致的性能与行为共享**。
- **解决方案（跨语言 C99 ABI）** | 采用所有语言的共同公约数——**纯 C99 ABI**（`libsynop_ffi`，`1,798` 个符号）作为中间边界，并在边界之上部署 `ffi_guard`（`catch_unwind` Panic 防火墙）、`1032B` `!needs_drop` TLS `ErrorSlot` 以及 **4 层 POD 大小验证**（`180` 个结构体），从源头阻断跨语言崩溃与内存污染。
- **支持生态** | Python（`PyO3`，研究与训练） · TypeScript（`Node-API v9`，Web/服务端） · C99/C++20（`-fno-exceptions -fno-rtti`，Unreal/嵌入式） · C#（`netstandard2.1` + IL2CPP，Unity） · Java 23（`Panama FFM`）/Kotlin（Android/iOS 后端）。
:::

---

## 1. 为什么多编程语言支持要使用跨语言 ABI？

AI 模型通常在 Python 中进行研究，但实际服务却运行在 Web 服务器（TypeScript）、游戏引擎（C++/Unreal · C#/Unity）、企业与移动端后端（Java/Kotlin · Android/iOS）、系统运行时（Rust/C）等**各不相同的语言环境**中。

最常见的做法是为每种语言分别实现一套引擎，但这样会导致各语言之间的计算结果发生偏差，维护成本也会飙升至 6 倍。SynOP 则反其道而行之，选择了**只实现一个 Rust 核心，并在其前端立起所有语言都能统一理解的“跨语言 ABI（C99 规范）”**这一策略。

```mermaid
flowchart TD
    CORE["单个 SynOP Rust 核心 (22 个 crate: 计算·训练·分布式·服务·诊断)"]:::copper
    ABI["解决方案: 通用跨语言 C99 ABI 边界 (libsynop_ffi: 1,798 符号 + 180 POD)"]:::teal
    FW["边界安全保障: PanicFirewall + 1032B ErrorSlot + 4 层 POD 验证"]:::slate
    PY["Python (PyO3 直连): 研究 · 训练 · Jupyter"]:::copper
    TS["TypeScript (Node-API v9 直连): Web · API 服务"]:::copper
    CPP["C99 / C++20: Unreal · 嵌入式 · 系统"]:::teal
    CS["C# / .NET / Unity (IL2CPP): 游戏 · 桌面端"]:::teal
    JVM["Java 23 (Panama FFM) / Kotlin: 后端 · Android/iOS"]:::teal

    CORE --> ABI
    ABI --> FW
    CORE --> PY
    CORE --> TS
    FW --> CPP
    FW --> CS
    FW --> JVM
```

这张图概括了 SynOP 多语言策略的全貌：
- **Python（`PyO3`）和 TypeScript（`Node-API v9`）** 通过原生扩展接口直接连接 Rust 核心。
- **C99/C++20、C#/Unity、Java 23/Kotlin** 通过通用的 **C99 ABI（`libsynop_ffi`）** 调用同一个核心。
- 后续各节将介绍 SynOP 为确保这套跨语言 ABI 在生产环境中稳定可靠而构建的**防火墙（`PanicFirewall`）与 4 层 POD 验证**的具体工作原理。

---

## 2. 预备核心术语

- **ABI（Application Binary Interface，应用程序二进制接口）**：并非函数名称（API），而是在编译后的二进制层面约定**参数放入哪些寄存器、结构体字段位于哪一字节偏移、内存由哪一方释放**的契约。由于 Rust 内部类型布局会随编译器版本变动，不能直接对外暴露。
- **FFI（Foreign Function Interface，外部函数接口）**：Python、C#、Java、C++ 等宿主语言直接调用原生共享库（`libsynop_ffi.so` / `.dll` / `.dylib`）中函数的桥梁。
- **栈展开（Stack Unwinding）与未定义行为（UB）**：Rust 发生 Panic 时会沿调用栈逐帧回退并执行析构函数。一旦栈展开穿过 `extern "C"` 边界，C/JVM/CLR 运行时无法解释 Rust 栈帧，从而触发**未定义行为（立即崩溃或内存破坏）**。
- **POD（Plain Old Data，`#[repr(C)]` 固定布局）**：不含构造函数、析构函数和指针间接引用，仅拥有**固定字节大小且遵循 C 语言字段排布规则**的纯数据结构（`!needs_drop`），确保 C#、Java、C++ 都能按字节完全一致地读取。
- **TLS（线程局部存储）与 `dlclose` 安全**：每个线程各自独有的全局错误缓冲区。如果该缓冲区持有堆 `String` 等带析构函数的对象，那么在宿主调用 `dlclose()` 卸载库后，线程结束时会执行**已被解除映射的析构代码**而导致段错误。
- **不透明句柄（Opaque Handle）**：隐藏内部 Rust 结构体定义的 8 字节指针（如 `SynopTensorHandle*`）。宿主不能直接解引用内部字段，只能通过提供的创建/调用/释放函数（`synop_*_free`）操作，以维持内存安全。

---

## 3. 常见问题与 SynOP 的解决思路

将多语言深度学习引擎部署至生产环境（如 Unity/Unreal 游戏引擎、JVM 后端、Python/Node 服务）时，边界故障往往沿着 4 条路径爆发：

1. **Panic 泄漏**：Rust 内部一旦发生 `unwrap()` 或越界 Panic 并穿透 `extern "C"` 栈帧，整个宿主进程将不可恢复地崩溃。
2. **NULL 或非法切片**：宿主语言的 GC 或非托管代码传入 NULL 指针或错误长度时，若未经校验直接解引用会立刻段错误。
3. **`dlclose` / `FreeLibrary` 之后崩溃**：在插件热重载场景下，基于堆内存的 TLS 错误对象析构函数会延迟执行，跳转到已释放的代码地址。
4. **静默结构体填充错位**：只要 C 头文件、C# `[StructLayout]`、Java `MemoryLayout` 中有一处差了 4 字节填充，字段就会在无报错的情况下相互错位，导致数值悄然损坏。

SynOP 通过 `crates/synop-ffi/src/firewall.rs` 以及**编译期/测试期 4 层布局锁定**从根源上消除这些风险：
- 所有 `extern "C"` 入口都包裹在 `ffi_guard`（`catch_unwind`）内，将 Panic 转化为状态码 `SYNOP_ERR_PANIC`（`255`）。
- 借助 `NonNull`、切片及有限性校验，NULL 一律返回 `SYNOP_ERR_NULL_POINTER`（`1`），`NaN`/`±Inf` 返回 `SYNOP_ERR_NON_FINITE`（`3`）。
- `ErrorSlot` 是可 `const` 初始化的 `1032B` `Copy` 结构体（`code: u32`, `len: u32`, `msg: [u8; 1024]`），并在编译期证明 `!needs_drop::<ErrorSlot>()`，彻底消除 `dlclose` 崩溃隐患。
- 以 `synop-opschema` 的 `SYNOP_SCHEMA_ABI_VERSION` 为单一真实来源（SSOT），在 **Rust → C99/C++20 → C# → Java 23 Panama** 全部 4 层执行 `size_of` / `_Static_assert` / `Unsafe.SizeOf` / `byteSize()` 校验。

---

## 4. 核心架构

:::cards
- **`ffi_guard`（`PanicFirewall`）** | 使用 `catch_unwind(AssertUnwindSafe(f))` 捕获全部 Rust Panic 与 `Err`，转换为固定宽度 `SynopStatus`（`u32`）
- **`1032B` `!needs_drop` `ErrorSlot`** | `code: u32` + `len: u32` + `msg: [u8; 1024]`（最长 `1023B` + NUL），保证 `dlclose`/`FreeLibrary` 时 0 次析构调用
- **入口守卫与 8B 不透明句柄** | `require_non_null`、`require_slice` 拒绝 NULL，且长度 `0` 时不解引用直接返回安全的 `&[]`；`synop_*_free` 对 NULL 为安全空操作
- **4 层 POD 布局锁定** | Rust `size_of`/`!needs_drop` → C99 `_Static_assert` 与 C++20 `static_assert` → C# `Unsafe.SizeOf<T>()` → Java 23 `ValueLayout` 与 `byteSize()`
:::

```mermaid
flowchart TD
    SSOT["单一真实来源: synop-opschema (SCHEMA_ABI_VERSION)"]:::copper
    L1["第 1 层 Rust (synop-ffi): size_of 与 !needs_drop 编译期断言"]:::teal
    L2["第 2 层 C99 / C++20 (cpp/include): _Static_assert / static_assert"]:::teal
    L3["第 3 层 C# / .NET / Unity: Unsafe.SizeOf<T>() 单元测试"]:::teal
    L4["第 4 层 Java 23 Panama / Kotlin: structLayout 与 byteSize() 校验"]:::teal
    NAT["Python (PyO3) 与 TypeScript (Node-API v9): 直连 Rust ABI"]:::copper

    SSOT --> L1
    L1 --> L2
    L2 --> L3
    L2 --> L4
    SSOT --> NAT
```

---

## 5. 与传统方案的差异

:::compare
- **无保护的 `extern "C"` 与堆 TLS** | Rust Panic 跨越边界引发 UB 并直接杀死进程；缺乏原始指针校验会导致 JVM/CLR/Python 宿主段错误；堆 TLS 析构器则会在 `dlclose` 之后触发崩溃。
- **SynOP `PanicFirewall` + 4 层 POD 验证** | 所有调用均经 `ffi_guard` 与 `NonNull` 守卫并返回结构化 `SynopStatus`；`1032B` `!needs_drop` TLS 确保 `dlclose` 安全；任何填充或大小偏差都会在编译/测试期立刻失败。
:::

---

## 6. 执行流程与 6 种开发语言映射

:::steps
1. **Rust 布局锁定（第 1 层）**：每个 `#[repr(C)]` POD 结构体都附带 `const _: () = { assert!(size_of::<T>() == N); assert!(!needs_drop::<T>()); };`，在编译期锁死字节大小与无析构特性。
2. **C99 / C++20 头文件校验（第 2 层）**：通过 `generated/include/synop_abi.h` 中的 `SYNOP_STATIC_ASSERT` 与 C++20 `static_assert` 强制全部字段大小与偏移一致（兼容 `-fno-exceptions -fno-rtti`）。
3. **托管运行时校验（第 3、4 层）**：C# 用 `Unsafe.SizeOf<T>()` 校验 blittable 结构体，Java 23 Panama 用 `MemoryLayout.structLayout(...)` + `byteSize()` 在下调（downcall）前校验字节大小。
4. **受保护的运行时调用协议**：宿主发起 `extern "C"` 调用后，`ffi_guard` 先清空当前线程 `ErrorSlot` 再执行核心逻辑；遇到错误或 Panic 时返回 `SynopStatus`，宿主随后通过 `synop_last_error_utf8(&len)` 读取 UTF-8 诊断信息。
5. **6 种开发语言对等支持**：`1,798` 个 C99 符号与 `180` 个固定 POD 在 **Rust · Python（`synop`） · TypeScript（`synop-node`） · C99/C++20 · C#/Unity · Java 23/Kotlin** 全部 6 种语言中保持一致的状态码与错误契约。
:::

```mermaid
sequenceDiagram
    autonumber
    participant Host as 宿主 (C / C++ / C# / Java)
    participant Firewall as PanicFirewall (ffi_guard)
    participant Core as RustCore (synop-*)
    participant TLS as ErrorSlotTLS (1032B Copy)

    Host->>Firewall: extern C 调用 (原始指针, 标量)
    Firewall->>TLS: clear_last_error() -> ErrorSlot::EMPTY
    Firewall->>Core: catch_unwind(AssertUnwindSafe(f))
    alt 正常成功
        Core-->>Firewall: Ok(())
        Firewall-->>Host: SYNOP_OK (0)
    else NULL / 非有限 / 计算错误
        Core-->>Firewall: Err((code, msg))
        Firewall->>TLS: set_last_error(code, msg[..1023] + NUL)
        Firewall-->>Host: SynopStatus (1..6)
        Host->>TLS: synop_last_error_utf8(&len)
    else 捕获 Rust Panic
        Core-->>Firewall: Err(panic payload)
        Firewall->>TLS: set_last_error(255, panic message)
        Firewall-->>Host: SYNOP_ERR_PANIC (255)
        Host->>TLS: synop_last_error_utf8(&len)
    end
```

---

## 7. 当前限制与注意事项

- **`panic = "abort"` 构建配置**：`ffi_guard` 的 `catch_unwind` 仅在 `panic = "unwind"`（默认值）下能捕获 Panic。如果将 Release 配置改为 `panic = "abort"`，发生 Panic 时将直接中止进程，而不会返回 `SYNOP_ERR_PANIC`。
- **错误消息长度与生命周期**：`ErrorSlot` 固定为 `1032B`，超过 `1023B` 的 UTF-8 消息会被截断尾部。此外，`synop_last_error_utf8` 返回的指针**仅在同一线程发生下一次 FFI 错误前有效**，若需长期保存应由宿主侧自行拷贝。
- **宿主缓冲区所有权**：`require_slice`/`require_slice_mut` 只保证对 NULL 与长度 `0` 安全。传入的指针是否真正指向 `len` 个有效元素、是否与其他线程不存在数据竞争，仍属调用方语言（C/C++/C#/Java）必须遵守的契约。

---

:::details 实现规范（`SynopStatus` 状态码 · `ErrorSlot` · 代表性固定 POD）

| 符号 / 结构体 | 取值 / 大小 | 对齐 / 规则 | 来源 / 验证层 |
| :--- | :--- | :--- | :--- |
| `SYNOP_OK` | `0u` | 正常返回 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NULL_POINTER` | `1u` | `NonNull::new` 拒绝 NULL | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_INVALID_ARG` | `2u` | 索引、形状或缓冲区容量越界 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_NON_FINITE` | `3u` | 域或张量入口出现 `NaN` / `±Inf` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_OUT_OF_DOMAIN` | `4u` | `DomainScalarError::OutOfDomain` | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_COMPUTE` | `5u` | 通用 `ComputeError` 映射 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_RL` | `6u` | 启用 `framework` feature 时的 RL 错误 | `firewall.rs`, `synop_c.h` |
| `SYNOP_ERR_PANIC` | `255u` | `ffi_guard` 通过 `catch_unwind` 捕获 | `firewall.rs`, `synop_c.h` |
| `ErrorSlot` | `1032 B` | `Copy`、`!needs_drop`，最长 `1023B` + NUL | `firewall.rs` |
| `SynopDeviceHandle` | `8 B` | `kind: u32` + `id: u32` | `generated/include/synop_abi.h` |
| `SynopNumericStatusInfo` | `12 B` | `align(4)`；2 个 `u32` + 4 个 `u8` 标志 | 4 层验证完成 |
| `SynopVisionBox4` | `16 B` | `!needs_drop` 边界框 POD | `vision.rs`, `synop_c_vision.h` |
| `SynopGrpoLossResult` | `40 B` | `align(8)`；5 个 `f64` 指标 | 4 层验证完成 |
| `SynopServeSamplingParams` | `48 B` | 采样参数 POD | 4 层验证完成 |
| `SynopTensorShapeSpec` | `72 B` | `dims[8]` (`i64`) + `rank: u8` + `_pad[7]` | `generated/include/synop_abi.h` |
| `SynopRlFlowGrpoConfig` | `80 B` | Flow-GRPO 训练器配置 POD | `rl_trainers.rs` |
| `SynopVisionLayerCatalog` | `128 B` | `!needs_drop` 视觉层尺寸表 | `vision.rs`, `synop_c_vision.h` |
| `SynopTensorMetaInfo` | `184 B` | 张量元数据快照 POD | `tensor.rs`, `synop_c_tensor.h` |
| `SynopModelCardInfo` | `208 B` | 模型卡片摘要 POD | `model.rs`, `synop_c_model.h` |
:::
